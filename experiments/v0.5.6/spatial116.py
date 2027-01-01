"""V0.5.6 VII. Factor spatial feedback, augmentation and the G6 proposal.

Only a single packet enters deployment. The next packet and expert closures
below are training labels for a local error-propagation approximation.
"""
import torch
import torch.nn.functional as F

import policy112 as old


NEW = ("Bias", "Clean", "Direct", "Robust", "Small", "Zero")
REFERENCE = dict(zip(NEW, (.125, .125, .125, .125, .0625, 0.)))
MULTI = ("Robust", "Small", "Zero")


def reference(x, alpha, beta):
    if alpha == .0625:
        # The quarter-strength reference relative to the measured origin.
        return .75 * old.origin(x) + .25 * old.ds.hand25(x, beta)
    return old.reference(x, alpha, beta)


class Relative(old.Relative):
    """Keep R12's head, initialization and physical re-standardization."""

    def __init__(self, name, prior, stats):
        if name not in NEW:
            raise ValueError("unknown spatial intervention")
        super().__init__("R12", prior, stats)
        self.name = name

    def reference(self, x):
        return reference(x, REFERENCE[self.name], self.base.beta)

    def correction(self, ids, skills, goals, hand):
        if self.name == "Bias":
            # Only the new head loses spatial inputs. G6 and the fitted
            # reference still get the same coordinates as in R12.
            goals = torch.zeros_like(goals)
            hand = torch.zeros_like(hand)
        return self.head(ids, skills, goals, hand, True)

    def predict_packet(self, x):
        if self.name != "Direct":
            return super().predict_packet(x)
        if set(x) != set(old.ds.INPUT):
            raise ValueError("unexpected information in online packet")
        ref = self.reference(x)
        # A zero initial head starts at ref, with no G6 action proposal.
        delta = self.correction(x["ids"], x["skills"], x["goals"], old.center(x))
        total = -self.norm_mean / self.norm_std + delta
        return ref + (total * self.norm_std + self.norm_mean), ref, total.flatten(1)


def buffers(b, ref, packets=114):
    """Index neighbors before sampling. Terminal rows point to themselves.

    b is fit112.prepare's trajectory-major observation/action bank. Its cache
    reader checks the previous packet against each preceding issued command.
    """
    x = {k: b[k] for k in ("ids", "skills", "goals", "hand", "fixed", "y")}
    n = len(ref)
    if packets < 2 or not n or n % packets or any(len(v) != n for v in x.values()):
        raise ValueError("expected complete aligned packet sequences")
    if x["y"].shape != ref.shape or ref.shape[1:] != (5, 14):
        raise ValueError("expected five full bimanual commands")
    x["ref"] = ref
    indices = torch.arange(n, device=ref.device)
    valid = (indices + 1) % packets != 0
    successor = indices + valid.long()
    return dict(x, valid=valid, **{"next_" + k: v[successor] for k, v in x.items()})


def weights(y, hand):
    """Training only. Expert closure is a proxy, not contact evidence."""
    jaw = y.reshape(-1, 5, 2, 7)[..., 6]
    prev = torch.cat((hand[:, None, :, 6], jaw[:, :-1]), dim=1)
    closing = (4. * (jaw - prev)).clamp(0., 1.)
    held = torch.minimum(jaw, prev).clamp(0., 1.)
    xy = 1. + .5 * held
    z = 1. + 2. * closing + held
    one = torch.ones_like(z)
    return torch.stack((xy, xy, z, one, one, one, z), -1).reshape_as(y)


def _prediction(m, b, offset=None, prefix=""):
    """Standardized residual prediction, target, and corresponding weight."""
    hand = b[prefix + "hand"]
    y, ref = b[prefix + "y"], b[prefix + "ref"]
    fixed = b[prefix + "fixed"]
    if m.name == "Direct":
        fixed = torch.zeros_like(fixed)
    start = hand if offset is None else hand + offset
    delta = m.correction(b[prefix + "ids"], b[prefix + "skills"],
                         b[prefix + "goals"], start)
    pred = (fixed - m.norm_mean) / m.norm_std + delta
    target = (y - ref - m.norm_mean) / m.norm_std
    if offset is not None:
        # Keep the demonstration target fixed under a shifted packet origin.
        change = offset.reshape(-1, 1, 14) * (1. - REFERENCE[m.name])
        target = target - change / m.norm_std
    weight = weights(y, hand) if m.name in MULTI else 1.
    return pred, target, weight


def _cost(pred, target, weight):
    return F.smooth_l1_loss(pred, target, reduction="none") * weight


def objective(m, b, noise):
    """Use the R12 draws and jitter. No simulator outcomes are read.

    For MULTI, propagate the local disturbed endpoint error into the next
    demonstrated origin. The head and reference respond to this offset; the
    original G6 proposal, camera features and goals stay on the demonstration.
    This is a differentiable two-packet surrogate, not an observed recovery.
    """
    fit = _cost(*_prediction(m, b)).mean()
    robust = propagate = fit.new_zeros(())
    if m.name != "Clean":
        pred, target, weight = _prediction(m, b, noise)
        robust = _cost(pred, target, weight).mean()
        if m.name in MULTI:
            cap = pred.new_tensor([.030, .030, .030, .125, .125, .125, .125])
            err = ((pred[:, -1] - target[:, -1]) * m.norm_std).reshape(-1, 2, 7)
            # Do not detach. The first packet is accountable for its effect
            # on the second. Limit extrapolation in this local approximation.
            shift = err.clamp(-cap, cap)
            cost = _cost(*_prediction(m, b, shift, "next_")).mean((1, 2))
            valid = b["valid"].to(cost.dtype)
            propagate = (cost * valid).sum() / valid.sum().clamp_min(1.)
    return fit + .15 * robust + .5 * propagate, dict(
        fit=fit, robust=robust, propagate=propagate)
