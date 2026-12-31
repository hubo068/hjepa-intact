"""Fixed C101, interchangeable image-free goals. All future inputs are loss-only.

G3 supervises the deployed +15-step slot. G4 adds +5 and the end of the
current joint skill. G5 adds object and hand-object targets. G6 also sends
the deployed intent through the frozen Actor during training.
"""
import torch
from torch import nn
from torch.nn import functional as F

import adapter106
import robotdata91 as ds
from tokens106 import fields


GROUPS = ("G3", "G4", "G5", "G6")
WINDOW = 7


def windows(data, ij):
    """Return current packet, teacher boundaries and offline validity.

    At the first changed assignment/skill the observed state still follows
    the final command of the old joint skill. No command of the next skill
    may enter a horizon. A change on either arm ends a joint skill. End
    labels are unavailable if the recording ends before the next boundary.
    """
    ids = data["ids"]
    rows, steps = ids.shape[:2]
    index = torch.as_tensor(ij, device=ids.device)
    if (index.ndim != 2 or index.shape[-1] != 2 or not len(index)
            or index.dtype not in (torch.long, torch.int32)):
        raise ValueError("expected nonempty (trajectory, start) integer pairs")
    if not ((index >= 0).all() and (index[:, 0] < rows).all() and
            (index[:, 1] < steps-3).all()):
        raise ValueError("window starts must have a +3 observation")
    raw = (index[:, 1:] + torch.arange(WINDOW, device=ids.device)).flatten()
    r = index[:, 0].long().repeat_interleave(WINDOW)
    t = raw.clamp_max(steps-1)
    # Colour is constant through a dispatch. The exact phase token increments
    # on every packet, so equality of those tokens cannot define a skill.
    color = (ids[r]-1)//54
    same = (color == color.gather(1, t[:, None, None].expand(-1, 1, 2))).all(-1)
    same &= (data["skills"][r] == data["skills"][r, t][:, None]).all(-1)
    timeline = torch.arange(steps, device=ids.device)
    after = timeline[None, :] > t[:, None]
    end = torch.where(after & ~same, timeline[None, :], steps).amin(1)
    times = torch.stack([t+1, t+3, end], -1)
    valid = (times <= end[:, None]) & (times < steps) & (raw < steps)[:, None]
    valid &= (ids[r, t] > 0).any(-1, keepdim=True)
    # All accepted roots have complete supervision. Explicitly reject any
    # unsupervised command on the path if a partial window is ever supplied.
    eligible = data["teach"][r].bool().all(-1)
    gaps = torch.where((timeline[None] >= t[:, None]) & ~eligible,
                       timeline[None], steps).amin(1)
    valid &= times <= gaps[:, None]
    return r, t, times.clamp_max(steps-1), valid


def object_labels(data, r, times, valid):
    """objects68 stores +5 and +20. Use the preceding packet's +5 only.

    At observation boundary j, packet j-1 refers to the old assignment
    even if j begins a new one. Hold is a state label. Loss/risk are
    interval labels and may not be shifted this way.
    """
    ix = (r[:, None], times-1)
    mask = valid[..., None] & data["object_valid"][ix][..., 0].bool()
    xyz = data["object_future"][ix][..., 0, :].detach()
    hold = data["object_hold"][ix][..., 0].detach()
    return xyz, hold, mask


def _mean(x, mask):
    return x.masked_fill(~mask, 0.).sum() / mask.sum().clamp_min(1)


class Goal107(nn.Module):
    """Same initialization and inference graph in all four training arms."""

    def __init__(self, base, name):
        super().__init__()
        if base.name != "C101" or name not in GROUPS:
            raise ValueError("expected C101 and one of G3, G4, G5, G6")
        self.name = name
        self.base = base.requires_grad_(False).eval()
        self.h0 = adapter106.H0()
        self.adapter = adapter106.GoalAdapter()
        # Identically allocated for all arms. This learned probe only sees z*
        # and never supplies features to H0 or the deployed Actor.
        self.relation = nn.Linear(192, 2*7)
        self.relation.requires_grad_(name in ("G5", "G6"))

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @property
    def norm_mean(self):
        return self.base.norm_mean

    @property
    def norm_std(self):
        return self.base.norm_std

    def state(self, x):
        return self.base.state(x)

    def reference(self, x):
        return self.base.reference(x)

    def _goals(self, z, x):
        if set(x) != set(ds.INPUT):
            raise ValueError("only deployed observations may enter H0")
        u, objects, observed, desired, b, slots = fields(x)
        return u, self.h0(z, u, objects, observed, desired, b, slots)

    def target(self, z, x):
        u, g = self._goals(z, x)
        return self.adapter(z, u, g, slot=1).z_star

    def _mean_action(self, z, intent, x):
        core = self.base.core
        prev = core.action_encoder(x["prev"].flatten(-2)[:, None])[:, 0]
        return core.intent_actor.action_mean(z, intent, prev)

    def predict_packet(self, x):
        if set(x) != set(ds.INPUT):
            raise ValueError("only deployed observations may enter the policy")
        z = self.state(x)
        mu = self._mean_action(z, self.target(z, x)-z, x)
        ref = self.reference(x)
        return ref + (mu.reshape_as(ref)*self.norm_std + self.norm_mean), ref, mu

    def objective(self, train, ij):
        """Train on seven current decisions per window. Start 0..110 at T=114.

        The masks depend on future observations only for supervision. The
        deployment call always uses slot 1, including at skill transitions.
        """
        r, t, times, valid = windows(train, ij)
        x = {k:train[k][r, t].detach() for k in ds.INPUT}
        with torch.no_grad():
            z = self.state(x)
            future = self.state({k:train[k][r[:, None], times] for k in ("robot", "views")})
        u, g = self._goals(z, x)
        pred = torch.stack([self.adapter(z, u, g, slot=i).z_star for i in range(3)], 1)
        use = valid & g.valid
        if self.name == "G3":
            use[:, 0] = False
            use[:, 2] = False
        goal = pred-z[:, None]
        change = future-z[:, None]
        latent = _mean((pred-future).square().mean(-1), use)
        direction = _mean(1.-F.cosine_similarity(goal, change, dim=-1),
                          use & (change.norm(dim=-1) > 1.e-5))
        relation = execute = latent.new_zeros(())
        nrel = nexec = use.new_zeros((), dtype=torch.long)
        if self.name in ("G5", "G6"):
            xyz, hold, mask = object_labels(train, r, times, use)
            nrel = mask.sum()
            read = self.relation(pred).unflatten(-1, (2, 7))
            # Absolute block XYZ, block minus TCP XYZ and hold per arm.
            scale = read.new_tensor([.15, .26, .16]*2)
            pose = F.smooth_l1_loss(read[..., :6], xyz/scale, reduction="none").mean(-1)
            held = F.binary_cross_entropy_with_logits(read[..., 6], hold.float(), reduction="none")
            relation = _mean(pose + .1*held, mask)
        if self.name == "G6":
            # No no_grad here. The frozen network must conduct the gradient
            # of the executable 5 x 14 packet back into the goal generator.
            nexec = use[:, 1].sum()
            mu = self._mean_action(z, goal[:, 1], x)
            label = (train["y"][r, t].detach()-self.reference(x)-self.norm_mean)/self.norm_std
            residual = F.smooth_l1_loss(mu.reshape_as(label), label, reduction="none")
            execute = _mean(residual.mean((-1, -2)), use[:, 1])
        total = latent + .1*direction + .5*relation + .2*execute
        terms = dict(latent=latent, direction=direction, relation=relation,
                     execute=execute, n5=use[:, 0].sum(), n15=use[:, 1].sum(),
                     nend=use[:, 2].sum(), nrel=nrel, nexec=nexec)
        return total, terms
