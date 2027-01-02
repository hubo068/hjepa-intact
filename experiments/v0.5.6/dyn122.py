"""VIII. One shared intent-conditioned affine actor, with no additive controller.

An original INTACT Actor predicts five rows of gains per hand, with the same
weights for the two hands. Relative positions are a fixed multiplication
basis. Every learned coefficient, including the intercept, comes from the
Actor. Setting all its coefficients to zero recovers just the 12.5% reference.
"""
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import dyn116
import net101
import original90
from actor97 import sequence, HORIZON
from robot92 import ds, stats92, SEEDS
from policy107 import checkpt, digest, key, step, PROJECT

FIT = "v056_fit122"
GROUPS = dyn116.GROUPS
ALPHA = .125
VERSION = "shared_arm_affine_122"


def hand_pose(x):
    """XYZ measured, remaining channels previous issued, matching the reference."""
    last = x["prev"][..., -1, :].float()
    actual = x["robot"][..., -1, :14].float()
    select = last.new_tensor([1, 1, 1, 0, 0, 0, 0] * 2, dtype=torch.bool)
    return (torch.where(select, actual, last) * last.new_tensor(ds.SCALE)).unflatten(-1, (2, 7))


def affine(coeff, x, hand):
    """Return standardized displacements from the reference, BEFORE subtracting mean."""
    lead = x["ids"].shape[:-1]
    assert hand.shape == (*lead, 2, 7) and coeff.shape == (*lead, 2, 5, 21)
    bias, own, block, paper, other = coeff.split((7, 7, 2, 2, 3), dim=-1)
    units = hand.new_tensor([.06, .10, .08, .5, .5, .5, .4])
    p = hand[..., :2]
    valid = (x["ids"] > 0).unsqueeze(-1)
    obj = ((x["goals"][..., :2] - p) * valid / .05).unsqueeze(-2)
    dest = ((x["goals"][..., 2:] - p) * valid / .05).unsqueeze(-2)
    relative = ((hand[..., :3] - hand.flip(-2)[..., :3]) / .25).unsqueeze(-2)
    v = bias + own * (hand / units).unsqueeze(-2)
    v = v + F.pad(block * obj + paper * dest, (0, 5)) + F.pad(other * relative, (0, 4))
    return v.transpose(-2, -3).reshape(*lead, 5, 14)


class Skill(dyn116.Skill):
    def __init__(self, name, beta, stats):
        super().__init__(name, beta, stats)
        lib, _ = original90.modules90()
        self.core.intent_actor = lib.IntentActionActor(
            embed_dim=192, action_emb_dim=192, action_dim=105,
            hidden_dim=1024, depth=3, dropout=0., min_log_std=-5., max_log_std=2.)
        # Both inverse paths receive exactly the same current assignment. Future
        # labels, next hand poses and next commands are never in this slot.
        self.clock = nn.Embedding(163, 192)
        self.skill = nn.Embedding(5, 192)
        self.arm = nn.Embedding(2, 192)

    def coefficients(self, z, intent, previous, x):
        if z.shape != intent.shape or z.shape != previous.shape:
            raise ValueError("mismatched state, intent or history")
        token = self.clock(x["ids"].long())
        token = token + .25 * (self.arm.weight + self.skill(x["skills"].long()))
        history = previous.unsqueeze(-2) + 2. * token
        expand = lambda a: a.unsqueeze(-2).expand_as(history).reshape(-1, 192)
        gains = self.core.intent_actor.action_mean(
            expand(z), expand(intent), history.reshape(-1, 192))
        return gains.reshape(*z.shape[:-1], 2, 5, 21)

    def predict_packet(self, x, goal=None):
        """Optional absolute z* for V0.6. Preserve gradients to an external planner."""
        if set(x) != set(ds.INPUT) or x["ids"].ndim != 2:
            raise ValueError("one causal packet per environment required")
        z = self.state(x)
        if goal is None:
            goal = self.target(z, x)
        if goal.shape != z.shape:
            raise ValueError("provide one absolute 192-dimensional goal per environment")
        h = self.core.action_encoder(x["prev"].flatten(-2)[:, None])[:, 0]
        gains = self.coefficients(z, goal - z, h, x)
        delta = affine(gains, x, hand_pose(x))
        ref = self.reference(x)
        # Report the same centered residual used by the independent simulator audit.
        mu = delta - self.norm_mean / self.norm_std
        return ref + delta * self.norm_std, ref, mu.flatten(-2)

    def objective(self, s, noise=None):
        """Paired deployment action loss, plus exactly the selected auxiliary losses."""
        core = self.core
        x = {k: s[k][:, :7] for k in ds.INPUT}
        # BC consumes no future frames, including in the feature encoder.
        z = self.state(s if self.opts["auxiliary"] else x)
        cur = z[:, :7]
        prediction = self.target(cur, x)
        valid = s["valid_goal"].float()

        def average(err):
            return (err * valid).sum() / valid.sum().clamp_min(1)

        y = s["y"][:, :7]
        h = core.action_encoder(x["prev"].flatten(-2))
        target = ds.normalize91(y - self.reference(x), stats92(self))
        weights = net101.action_weight(y, x["prev"], self.opts)
        origin = hand_pose(x)
        mean = self.norm_mean / self.norm_std

        def score(gains):
            mu = affine(gains, x, origin) - mean
            return net101.action_error(mu, target, weights, False)

        direct = self.coefficients(cur, prediction - cur, h, x)
        goal = average(score(direct))
        # Local sensitivity to mis-tracking. Only perturb the affine basis and
        # reference origin. This is not a simulated physical recovery episode.
        if noise is not None:
            assert noise.shape == origin.shape
            jittered = affine(direct, x, origin + noise) - mean
            diff = (1. - ALPHA) * noise.flatten(-2).unsqueeze(-2) / self.norm_std
            jitter = net101.action_error(jittered, target - diff, weights, False)
            goal = goal + .15 * average(jitter)
        terms = dict(goal=goal)
        total = goal
        if self.opts["auxiliary"]:
            teacher = z[:, HORIZON:HORIZON + 7].detach()
            terms["adapter"] = average((prediction - teacher).square().mean(-1))
            terms["sig"] = core.sigreg(z[:, :8].transpose(0, 1))
            total = total + .05 * terms["adapter"] + .02 * terms["sig"]
        if self.opts["forward"]:
            absolute = (y / y.new_tensor(ds.SCALE)).flatten(-2)
            fwd = original90.forward90(core, z[:, :8], core.action_encoder(absolute))
            terms["forward"] = F.mse_loss(fwd, z[:, 1:8])
            total = total + .1 * terms["forward"]
        if self.opts["local"]:
            local = self.coefficients(cur, self.local_intent(s, z), h, x)
            terms["local"] = score(local).mean()
            total = total + .1 * terms["local"]
        return total, terms


def create(name, seed, beta, stats):
    torch.manual_seed(seed)
    return Skill(name, beta, stats)


def restore(path, device="cpu", *, expected=None):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("version") != VERSION or ck.get("alpha") != ALPHA:
        raise ValueError("wrong model revision or action normalization")
    if expected is not None and (ck["name"], ck["seed"]) != expected:
        raise ValueError("unexpected group or seed")
    with patch.object(original90, "AUTHOR", PROJECT / original90.AUTHOR):
        m = create(ck["name"], ck["seed"], ck["beta"], ck["stats"])
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().to(device)


def load_actor(j):
    name, seed = j["policy"], j["training"]
    if (name not in GROUPS or seed not in SEEDS or j["dir"] != FIT or j["key"] != key(name, seed)):
        raise ValueError("unregistered checkpoint")
    path = checkpt(j)
    if digest(path) != j["weights"]:
        raise ValueError("checkpoint digest mismatch")
    return restore(path, expected=(name, seed)).requires_grad_(False)
