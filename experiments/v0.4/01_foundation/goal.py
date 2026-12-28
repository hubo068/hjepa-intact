"""V0.4 offline residual-goal experiment on top of a frozen INTACT model."""

import torch
from torch import nn
from torch.nn import functional as F


class GoalNet(nn.Module):
    """Predict dz from the current observation and optional scene embeddings.

    The default is a current-state-only ablation. The conditioned network
    requires all six embeddings from the current scene or past observations.
    """

    widths = dict(block=128, zone=128, spatial=64, stage=32, color=16, arm=16)

    def __init__(self, conditioned=False):
        super().__init__()
        self.conditioned = conditioned
        width = 384 + (sum(self.widths.values()) if conditioned else 0)
        self.mlp = nn.Sequential(
            nn.Linear(width, 1024), nn.GELU(),
            nn.Linear(1024, 1024), nn.GELU(),
            nn.Linear(1024, 384),
        )

    def forward(self, z, **conditions):
        if z.size(-1) != 384:
            raise ValueError("expected [...,384] latent")
        if self.conditioned:
            if conditions.keys() != self.widths.keys():
                raise ValueError(f"expected embeddings {tuple(self.widths)}")
            for key, width in self.widths.items():
                if conditions[key].shape != (*z.shape[:-1], width):
                    raise ValueError(f"invalid {key} embedding shape")
            z = torch.cat([z] + [conditions[key] for key in self.widths], dim=-1)
        elif conditions:
            raise ValueError("scene embeddings require GoalNet(conditioned=True)")
        return self.mlp(z)


def freeze_for_goal(*modules):
    """Freeze the observation encoder and INTACT before fitting GoalNet."""
    for module in modules:
        module.eval().requires_grad_(False)
        module.zero_grad(set_to_none=True)


def goal_loss(goal, intact, z, ref, prev, actions, remaining=None,
              w_latent=1., w_action=1., **conditions):
    """Train with a future reference and a normalized five-command block.

    Supply ref from t+20 within the episode for the fixed-horizon ablation.
    For annotated stages, use ref at min(t+20, end) and remaining=end-t.
    Stage intervals are [start,end). Only valid actions enter the mean.
    """
    if intact.training or any(p.requires_grad for p in intact.parameters()):
        raise ValueError("call freeze_for_goal(encoder, intact) before training")
    if (ref.shape != z.shape or prev.shape != (*z.shape[:-1], 5, 14)
            or actions.shape != prev.shape):
        raise ValueError("expected matching latents and [...,5,14] action blocks")

    z = z.detach()
    dz = goal(z, **conditions)
    target = z + dz
    # Gradients through the frozen actor teach the generator control consistency.
    mu = intact.direct(z, target, prev.detach())
    latent = F.mse_loss(target.float(), ref.detach().float())
    labels = actions.detach().float()
    if remaining is None:
        action = F.smooth_l1_loss(mu.float(), labels)
    else:
        remaining = torch.as_tensor(remaining, device=mu.device)
        if (remaining.shape != z.shape[:-1] or remaining.is_floating_point()
                or (remaining <= 0).any()):
            raise ValueError("expected positive integer steps per sample")
        valid = torch.arange(5, device=mu.device) < remaining.unsqueeze(-1)
        # Mask even non-finite padding before evaluating Smooth L1.
        action = F.smooth_l1_loss(mu.float()[valid], labels[valid])
    return dict(loss=w_latent * latent + w_action * action, latent=latent,
                action=action, mu=mu, dz=dz)
