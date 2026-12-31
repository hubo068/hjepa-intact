"""V0.5.6 supplement III. Shared 5 x 14 actor with a visual local intent.

Only the training objective changes. Current measured state, command history,
short goal adapter, Hand25 and the one-packet online path are those of actor97.
Future views and the weights below never enter the deployed observation.
"""
import torch
import torch.nn.functional as F

import actor97
import original90
import robot92
from actor97 import HORIZON, LEGACY, ds, sequence, step
from robot92 import stats92


FACTORS = ("Swing", "Axis", "Shape")
SPLIT = FACTORS + tuple("No" + k for k in FACTORS)
AUX = ("Stable", "StableNoF", "StableNoI", "StableNone")
GROUPS = ("C101", "Full") + SPLIT + ("Vis",) + AUX


def options(name):
    if name not in GROUPS:
        raise ValueError("unknown net101 intervention: " + str(name))
    # Each partial intervention shares both C101 dynamics losses. Vis changes
    # the local intent only. Hold weighting stays fixed throughout the 2x2.
    def on(factor):
        return name == "Full" or name == factor or (
            name in SPLIT and name.startswith("No") and name != "No" + factor)

    return dict(mean=True, issued=False, predicted=True,
                motion=name in SPLIT or name == "Full",
                swing=on("Swing"), axis=on("Axis"), shape=on("Shape"),
                hold=name in AUX, visual=name == "Vis" or name in AUX,
                forward=name not in ("StableNoF", "StableNone"),
                local=name not in ("StableNoI", "StableNone"))


def action_weight(y, prev, opts):
    """Training labels only. The five rows use one common past issued endpoint.

    Both arms have the same gain. A large closing or opening step on its own
    cannot receive the full sustained-closure weight. This proxy only measures
    demonstrated closure, not verified physical contact.
    """
    y0 = prev[..., -1:, :] * y.new_tensor(ds.SCALE)
    if opts["hold"]:
        jaw = y.unflatten(-1, (2, 7))[..., 6:7]
        prior = y0.unflatten(-1, (2, 7))[..., 6:7]
        held = torch.minimum(jaw, prior).clamp(0., 1.)
        selected = y.new_tensor([0., 0., 1., 0., 0., 0., 1.])
        return (1. + .5 * held * selected).flatten(-2)
    weight = 1.
    if opts["swing"]:
        scale = y.new_tensor([.025, .025, .015, .3, .3, .3, .25] * 2)
        weight = 1. + 2. * ((y - y0).abs() / scale).clamp(max=1.)
    if opts["axis"]:
        weight = weight * y.new_tensor([1.5, 1.5, 2., .5, .5, .5, 2.] * 2)
    return weight


def action_error(mu, a, weight, shape):
    """Per trajectory and transition. Never couple unrelated minibatch rows."""
    value = (F.smooth_l1_loss(mu, a, reduction="none") * weight).mean((-2, -1))
    if shape:
        delta = F.smooth_l1_loss(mu[:, :, 1:] - mu[:, :, :-1],
                                 a[:, :, 1:] - a[:, :, :-1], reduction="none")
        value = value + .25 * delta.mean((-2, -1))
    return value


class Skill(actor97.Skill):
    def __init__(self, name, beta, stats):
        # The constructor must consume exactly the C101 random stream. No new
        # parameters, buffers, normalization state or per-arm control hooks.
        super().__init__("C101", beta, stats)
        self.name = name
        self.opts = options(name)
        self.core.predictor.requires_grad_(self.opts["forward"])
        self.core.pred_proj.requires_grad_(self.opts["forward"])

    def visual_intent(self, views):
        """Only this vision tensor can convey a next-frame observation.

        Share the frame-local camera and state MLP. The zero prefix makes
        both endpoints independent of measured poses, tracking errors,
        command histories, phase labels and controller targets.
        """
        v = self.camera(views.float()).flatten(-2)
        zeros = v.new_zeros((*v.shape[:-1], 5 * 28))
        u = self.observation(torch.cat((zeros, v), dim=-1))
        return u[:, 1:] - u[:, :-1]

    def local_intent(self, s, z):
        if not self.opts["local"]:
            raise RuntimeError("local loss disabled")
        if self.opts["visual"]:
            return self.visual_intent(s["views"][:, :8])
        return z[:, 1:8] - z[:, :7]

    def objective(self, s):
        # Retain exact legacy training for the reference checkpoints.
        if self.name in ("C101", "Full"):
            return super().objective(s)
        return self.factored_objective(s)

    def factored_objective(self, s):
        m = self.core
        z = self.state(s)
        cur = z[:, :7]
        task = {k: s[k][:, :7] for k in ds.INPUT}
        target = z[:, HORIZON:HORIZON + 7].detach()
        valid = s["valid_goal"].float()
        prediction = self.target(cur, task)

        def avg(err):
            return (err * valid).sum() / valid.sum().clamp_min(1)

        terms = dict(adapter=avg((prediction - target).square().mean(-1)),
                     sig=m.sigreg(z[:, :8].transpose(0, 1)))
        total = .05 * terms["adapter"] + .02 * terms["sig"]
        y = s["y"][:, :7]
        a = ds.normalize91(y - self.reference(task), stats92(self))
        h = m.action_encoder(task["prev"].flatten(-2))
        if self.opts["forward"]:
            absolute = (y / y.new_tensor(ds.SCALE)).flatten(-2)
            fwd = original90.forward90(m, z[:, :8], m.action_encoder(absolute))
            terms["forward"] = F.mse_loss(fwd, z[:, 1:8])
            total = total + .1 * terms["forward"]

        weight = action_weight(y, task["prev"], self.opts)

        def error(delta):
            mu = m.intent_actor.action_mean(cur, delta, h).reshape_as(a)
            return action_error(mu, a, weight, self.opts["shape"])

        if self.opts["local"]:
            terms["local"] = error(self.local_intent(s, z)).mean()
            total = total + .1 * terms["local"]
        terms["goal"] = avg(error(prediction - cur))
        return total + terms["goal"], terms


def create(name, seed, beta, stats):
    torch.manual_seed(seed)
    return Skill(name, beta, stats)


def restore(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["name"] in LEGACY:
        del ck
        return robot92.restore92(path, device)
    m = create(ck["name"], ck["seed"], ck["beta"], ck["stats"])
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().to(device)


def audit_inverse(m, s):
    """Probe the actual local loss on a CPU pilot, without an optimizer step.

    Boundary 7 is the next observation of the last local pair and is never
    a current input in these seven transitions. Take gradients from local
    alone: the separate Forward teacher intentionally still uses measured
    future state. The reconstruction statistic diagnoses the *old* shortcut
    available in the raw cache; it is not used in the objective.
    """
    from sensor65 import DELTA

    if not m.opts["local"] or s["robot"].device.type != "cpu":
        raise ValueError("requires an active local branch and CPU examples")
    data = dict(s)
    keys = ("robot", "prev", "views")
    for key in keys:
        data[key] = s[key].detach().clone().requires_grad_()
    prior = m.training
    try:
        m.eval()
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            local = m.objective(data)[1]["local"]
            robot, prev, views = torch.autograd.grad(local, [data[k] for k in keys])
            with torch.no_grad():
                altered = {k: v.detach().clone() for k, v in data.items()}
                for k in ("robot", "prev"):
                    altered[k][:, 7] = 1. - altered[k][:, 7]
                delta = (m.objective(altered)[1]["local"] - local).abs()
    finally:
        m.train(prior)
    q = s["robot"][:, 1:8].detach()
    issued = q[..., :14] * q.new_tensor(ds.SCALE) - q[..., 14:] * q.new_tensor(DELTA.tolist() * 2)
    diff = (issued - s["y"][:, :7].detach()).abs()
    a = dict(visual=m.opts["visual"],
             measured_l1=float(robot[:, 7, :, :14].abs().sum()),
             tracking_l1=float(robot[:, 7, :, 14:].abs().sum()),
             prev_l1=float(prev[:, 7].abs().sum()),
             views_l1=float(views[:, 7].abs().sum()),
             perturb_loss=float(delta),
             reconstruction_max=float(diff.max()),
             reconstruction_mean=float(diff.mean()))
    assert a["prev_l1"] == 0 and a["views_l1"] > 0
    if a["visual"]:
        assert a["measured_l1"] == a["tracking_l1"] == a["perturb_loss"] == 0
    else:
        assert a["measured_l1"] > 0 and a["tracking_l1"] > 0
    return a
