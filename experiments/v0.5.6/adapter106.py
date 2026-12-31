"""Image-free relation goals. No demonstrations, future tensors or task clocks enter H0.

The caller supplies current object/hand tokens, a desired relation, skill and
three requested horizons (5 steps, 15 or 25 steps, skill endpoint). Horizon
codes b encode durations, sample period and domain, never remaining expert time.
Online validity means that the request has evidence. Future supervision masks
belong exclusively to adapter_loss.
"""
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Goals(NamedTuple):
    """Shared H0 / future H-JEPA interface, with three slots per sample."""
    g: Tensor            # B x 3 x 256
    confidence: Tensor   # B x 3, learned scores, uncalibrated
    b: Tensor            # B x 3 x 32
    valid: Tensor        # B x 3, bool


class Goal(NamedTuple):
    z_star: Tensor
    intent: Tensor
    valid: Tensor        # B, bool. A false entry must not be sent to the actor.


def _mask(mask, shape):
    if mask.dtype != torch.bool or mask.shape != shape:
        raise ValueError(f"expected a boolean mask of shape {shape}")


class H0(nn.Module):
    """Reactive baseline. No candidate-action rollout or object ground truth."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(192 + 64 + 256 + 32, 256)
        self.slot = nn.Embedding(3, 256)
        self.cross = nn.ModuleList(nn.MultiheadAttention(256, 4, batch_first=True)
                                   for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(256) for _ in range(2))
        self.decode = nn.ModuleList(nn.TransformerDecoderLayer(
            256, 4, dim_feedforward=1024, dropout=0., activation="gelu",
            batch_first=True) for _ in range(3))
        self.score = nn.Linear(256, 1)

    def forward(self, z, u, objects, object_valid, desired, b, valid):
        n = len(z)
        if (z.shape != (n, 192) or u.shape != (n, 64) or desired.shape != (n, 256)
                or b.shape != (n, 3, 32) or objects.ndim != 3
                or objects.shape[0] != n or objects.shape[-1] != 256):
            raise ValueError("invalid H0 features")
        _mask(object_valid, objects.shape[:2])
        _mask(valid, (n, 3))
        valid = valid & object_valid.any(1, keepdim=True)
        b = b.masked_fill(~valid[..., None], 0.)
        context = torch.cat((z, u), -1)[:, None]
        shared = torch.cat((context, desired[:, None]), -1).expand(-1, 3, -1)
        x = self.query(torch.cat((shared, b), -1)) + self.slot.weight
        # Append a context token to both sequences so attention is finite even
        # with no usable objects or requests. Such examples are still invalid.
        memory = torch.cat((objects.masked_fill(~object_valid[..., None], 0.), context), 1)
        key_mask = F.pad(~object_valid, (0, 1), value=False)
        for attn, norm in zip(self.cross, self.norm):
            y = attn(x, memory, memory, key_padding_mask=key_mask, need_weights=False)[0]
            x = norm(x + y)
        x = torch.cat((x, context), 1)
        query_mask = F.pad(~valid, (0, 1), value=False)
        for layer in self.decode:
            x = layer(x, memory, tgt_key_padding_mask=query_mask, memory_key_padding_mask=key_mask)
        g = x[:, :3].masked_fill(~valid[..., None], 0.)
        confidence = self.score(g).squeeze(-1).sigmoid().masked_fill(~valid, 0.)
        return Goals(g, confidence, b, valid)


class GoalAdapter(nn.Module):
    """Convert a selected relation and the skill endpoint into the Actor space."""

    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(32 + 2 + 2, 32)
        self.net = nn.Sequential(
            nn.Linear(800, 768), nn.LayerNorm(768), nn.GELU(),
            nn.Linear(768, 384), nn.LayerNorm(384), nn.GELU(), nn.Linear(384, 192))

    def forward(self, z, u, goals, slot=0):
        g, confidence, b, valid = goals
        n = len(z)
        _mask(valid, (n, 3))
        if (slot not in (0, 1, 2) or z.shape != (n, 192) or u.shape != (n, 64)
                or g.shape != (n, 3, 256) or b.shape != (n, 3, 32)
                or confidence.shape != (n, 3)):
            raise ValueError("invalid goal interface")
        mask = valid[:, [slot, 2]]
        features = g[:, [slot, 2]].masked_fill(~mask[..., None], 0.).flatten(1)
        scores = confidence[:, [slot, 2]].masked_fill(~mask, 0.)
        active = valid[:, slot]
        code = b[:, slot].masked_fill(~active[:, None], 0.)
        cond = self.condition(torch.cat((code, scores, mask.to(code.dtype)), -1))
        delta = self.net(torch.cat((z, u, features, cond), -1))
        z_star = z + delta.masked_fill(~active[:, None], 0.)
        return Goal(z_star, z_star - z, active)


def _frozen(module):
    if module is None or module.training or any(p.requires_grad for p in module.parameters()):
        raise ValueError("use a frozen eval-mode actor or relation readout")


def adapter_loss(out, z, teacher, target_valid, *, readout=None, target_relation=None,
                 actor=None, prev=None, action=None, latent=1., direction=.1,
                 relation=.5, execute=.2, eps=1.e-5):
    """Train only on eligible examples. All teacher tensors are stopped here.

    prev is the encoded previous packet. action is in the actor's normalized
    space (B x 5 x 14). Setting a weight to zero removes that loss and bypasses
    any associated frozen network. No no_grad around the actor or readout.
    """
    _mask(target_valid, (len(z),))
    if teacher.shape != z.shape or z.shape != out.z_star.shape or eps <= 0:
        raise ValueError("invalid teacher state or displacement threshold")
    use = out.valid & target_valid
    pred, future = out.z_star[use], teacher.detach()[use]
    delta = out.intent[use]
    terms = {}
    total = pred.sum() * 0.
    if latent:
        terms["latent"] = (pred - future).square().mean() if pred.numel() else pred.sum()
        total = total + latent * terms["latent"]
    if direction:
        change = future - z.detach()[use]
        moved = change.norm(dim=-1) > eps
        dist = 1. - F.cosine_similarity(delta[moved], change[moved], dim=-1)
        terms["direction"] = dist.mean() if dist.numel() else dist.sum()
        total = total + direction * terms["direction"]
    if relation:
        _frozen(readout)
        if target_relation is None or target_relation.shape != (len(z), 256):
            raise ValueError("expected B x 256 relation supervision")
        if pred.numel():
            decoded = readout(pred)
            target = target_relation.detach()[use]
            if decoded.shape != target.shape:
                raise ValueError("readout shape mismatch")
            terms["relation"] = F.mse_loss(decoded, target)
        else:
            terms["relation"] = pred.sum()
        total = total + relation * terms["relation"]
    if execute:
        _frozen(actor)
        if (prev is None or prev.shape != z.shape or action is None
                or action.shape != (len(z), 5, 14)):
            raise ValueError("expected encoded previous packet and B x 5 x 14 action")
        if pred.numel():
            mu = actor.action_mean(z.detach()[use], delta, prev.detach()[use])
            target = action.detach()[use].flatten(1)
            if mu.shape != target.shape:
                raise ValueError("actor shape mismatch")
            terms["execute"] = F.smooth_l1_loss(mu, target)
        else:
            terms["execute"] = pred.sum()
        total = total + execute * terms["execute"]
    return total, terms
