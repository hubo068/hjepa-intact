"""V0.5.6 VII: matched, from-scratch direct BC and 2x2 auxiliary losses.

All five policies share the same causal actor, task condition, 12.5% reference,
input buffers, label mask and demonstrated-closure weighting. The INTACT cells
add a detached +3 goal teacher and SIGReg to BC, then cross Forward with a
purely visual local inverse intent. Only training uses these auxiliaries.
"""
import math

import torch

import net101
from actor97 import sequence
from robot92 import ds, stats92


GROUPS = ("BC", "I00", "I10", "I01", "I11")
CELLS = {"BC": "StableNone", "I00": "StableNone", "I10": "StableNoI",
         "I01": "StableNoF", "I11": "Stable"}


def options(name):
    if name not in CELLS:
        raise ValueError("unregistered dynamic intervention " + str(name))
    return dict(net101.options(CELLS[name]), auxiliary=name != "BC")


class Skill(net101.Skill):
    def __init__(self, name, beta, stats):
        flags = options(name)
        # No inherited weights. Each branch consumes the same initialization
        # stream, including predictor parameters that may never be optimized.
        super().__init__(CELLS[name], beta, stats)
        self.name, self.opts = name, flags

    def reference(self, x):
        # Both packet batches and [batch, transition] sequences. Interpolate
        # Hand25 with measured TCP XYZ and previous issued rotation/closure.
        prev = x["prev"][..., -1:, :].float()
        hand = x["robot"][..., -1:, :14].float()
        mask = prev.new_tensor([1, 1, 1, 0, 0, 0, 0] * 2, dtype=torch.bool)
        origin = torch.where(mask, hand, prev) * prev.new_tensor(ds.SCALE)
        return .5 * (ds.hand25(x, self.beta) + origin)

    def objective(self, s):
        if self.opts["auxiliary"]:
            return self.factored_objective(s)
        # Conditional BC optimizes the exact deployed command loss. No SIGReg,
        # goal teacher, next observation, Forward or inverse pass is evaluated.
        task = {k: s[k][:, :7] for k in ds.INPUT}
        y = s["y"][:, :7]
        a = ds.normalize91(y - self.reference(task), stats92(self))
        z = self.state(task)
        goal = self.target(z, task)
        h = self.core.action_encoder(task["prev"].flatten(-2))
        mu = self.core.intent_actor.action_mean(z, goal - z, h).reshape_as(a)
        weight = net101.action_weight(y, task["prev"], self.opts)
        error = net101.action_error(mu, a, weight, self.opts["shape"])
        valid = s["valid_goal"].float()
        loss = (error * valid).sum() / valid.sum().clamp_min(1)
        return loss, {"goal": loss}


def create(name, seed, beta, stats):
    torch.manual_seed(seed)
    return Skill(name, beta, stats)


def restore(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = create(ck["name"], ck["seed"], ck["beta"], ck["stats"])
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().to(device)


def _gradients(loss, parts):
    """Read gradient norms per module, without updating parameters or .grad."""
    groups = {k: [p for p in m.parameters() if p.requires_grad] for k, m in parts.items()}
    params = [p for group in groups.values() for p in group]
    grads = iter(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True))
    values = {}
    for k, group in groups.items():
        present = [v for _ in group if (v := next(grads)) is not None]
        values[k] = math.sqrt(sum(float(v.detach().square().sum()) for v in present))
        assert math.isfinite(values[k])
    return values


def pilot(m, s):
    """CPU gradient and information-flow checks before committing a training run."""
    if next(m.parameters()).device.type != "cpu" or s["robot"].device.type != "cpu":
        raise ValueError("pilot requires a CPU model and CPU samples")
    parts = dict(actor=m.core.intent_actor, goal=m.goal, action=m.core.action_encoder,
                 camera=m.camera, observation=m.observation, forward=m.core.predictor)
    expected = {"goal"}
    if m.opts["auxiliary"]:
        expected.update(("adapter", "sig"))
    expected.update(k for k in ("local", "forward") if m.opts[k])
    previous = m.training
    try:
        m.eval()
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            total, terms = m.objective(s)
            assert set(terms) == expected and torch.isfinite(total)
            gradients = _gradients(total, parts)
            assert all((v > 0.) == (k != "forward" or m.opts["forward"])
                       for k, v in gradients.items())
            branches = {}
            for k in ("goal", "forward", "local"):
                if k not in terms:
                    continue
                g = branches[k] = _gradients(terms[k], parts)
                assert g["observation"] > 0 and g["camera"] > 0
                assert (g["forward"] > 0) == (k == "forward")
                assert (g["actor"] > 0) == (k != "forward")
                assert (g["goal"] > 0) == (k == "goal")
                if k != "forward":
                    assert g["action"] > 0
            inverse = net101.audit_inverse(m, s) if m.opts["local"] else None
            return dict(gradients=gradients, branches=branches, inverse=inverse,
                        terms={k: float(v.detach()) for k, v in terms.items()})
    finally:
        m.train(previous)
