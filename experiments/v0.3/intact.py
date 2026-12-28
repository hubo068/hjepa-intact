"""V0.3 low-level INTACT adaptation for encoded ManipArena observations.

The caller supplies eight encoded observations spaced five frames apart.
All action tensors use the same training-only normalization, including the
raw zero padding of history at the start of an episode. The model never
receives current expert actions on the actor path.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def sigreg(z, projections=1024, knots=17):
    """Integrate the projected characteristic-function error per time step.

    Compare each time slice across its batch of episodes. Integrate over
    [-3, 3] by symmetry. Keep the statistic in float32 under AMP.
    """
    with torch.autocast(device_type=z.device.type, enabled=False):
        directions = torch.randn(projections, z.size(-1), device=z.device,
                                 dtype=torch.float32)
        projected = F.linear(z.float(), F.normalize(directions, dim=-1))
        t = torch.linspace(0, 3, knots, device=z.device, dtype=torch.float32)
        phase = projected.unsqueeze(-1) * t
        gaussian = torch.exp(-0.5 * t.square())
        gap = (phase.cos().mean(0) - gaussian).square() + phase.sin().mean(0).square()
        return 2 * z.size(0) * torch.trapezoid(gap * gaussian, t, dim=-1).mean()


def gaussian_nll(mu, log_std, target):
    """Mean per scalar, including the normalizing constant."""
    delta = (target.float() - mu.float()) * (-log_std.float()).exp()
    return (0.5 * delta.square() + log_std.float() + 0.5 * math.log(2 * math.pi)).mean()


class Intact(nn.Module):
    """Shared action embedding, causal dynamics and two uses of one actor."""

    def __init__(self, w_sig=0.1, w_local=1.0, w_goal=1.0, projections=1024):
        super().__init__()
        self.w_sig, self.w_local, self.w_goal = w_sig, w_local, w_goal
        self.projections = projections
        self.action_encoder = nn.Linear(70, 384)
        self.inputs = nn.Linear(768, 384)
        self.position = nn.Parameter(torch.randn(3, 384) * 0.02)
        self.register_buffer("causal", torch.ones(3, 3, dtype=torch.bool).triu(1))
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(384, 6, 1536, dropout=0., activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(4)
        ])
        self.delta = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 384))
        # Initialize dynamics close to the identity baseline.
        nn.init.normal_(self.delta[-1].weight, std=0.001)
        nn.init.zeros_(self.delta[-1].bias)
        self.actor = nn.Sequential(
            nn.Linear(4 * 384, 1024), nn.GELU(),
            nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 140),
        )

    def predict(self, z, actions):
        """Predict z[t+1] for every [B,T] position using at most three pairs."""
        b, steps, width = z.shape
        if width != 384 or steps < 1 or actions.shape != (b, steps, 5, 14):
            raise ValueError("predict expects [B,T,384] and [B,T,5,14] with T >= 1")
        act = self.action_encoder(actions.flatten(-2))
        tokens = self.inputs(torch.cat((z, act), dim=-1))
        # A band mask alone would leak earlier context through deeper layers.
        # Keep each trailing window separate. Empty prefix slots are fixed BOS.
        windows = F.pad(tokens, (0, 0, 2, 0)).unfold(1, 3, 1).transpose(-1, -2)
        x = windows.reshape(b * steps, 3, width) + self.position
        for layer in self.layers:
            x = layer(x, src_mask=self.causal)
        return z + self.delta(x[:, -1]).reshape(b, steps, width)

    def _distribution(self, z, intent, history_embedding):
        features = torch.cat((z, intent, z * intent, history_embedding), dim=-1)
        mu, log_std = self.actor(features).chunk(2, dim=-1)
        return mu.unflatten(-1, (5, 14)), log_std.clamp(-5, 2).unflatten(-1, (5, 14))

    def direct(self, z, goal, previous_actions):
        """Return normalized means [...,5,14]. No Forward pass or expert labels.

        Gradients to the goal are retained for a subsequent goal generator.
        Only the training-time expert endpoint in forward() is detached.
        """
        if z.size(-1) != 384 or previous_actions.shape != (*z.shape[:-1], 5, 14):
            raise ValueError("direct expects [...,384] and [...,5,14]")
        history = self.action_encoder(previous_actions.flatten(-2))
        return self._distribution(z, goal - z, history)[0]

    def forward(self, z, actions, previous_actions):
        if (z.ndim != 3 or z.shape[1:] != (8, 384)
                or actions.shape != (z.size(0), 7, 5, 14)
                or previous_actions.shape != actions.shape):
            raise ValueError("expected [B,8,384] and two [B,7,5,14] tensors")
        now, nxt = z[:, :-1], z[:, 1:]
        pred = self.predict(now, actions)
        prediction_loss = F.mse_loss(pred.float(), nxt.float())
        regularizer = sigreg(z, self.projections)
        world = prediction_loss + self.w_sig * regularizer

        history = self.action_encoder(previous_actions.flatten(-2))
        mu_l, log_l = self._distribution(now, nxt - now, history)
        mu_g, log_g = self._distribution(now, z[:, -1:].detach() - now, history)
        local = gaussian_nll(mu_l, log_l, actions)
        goal = gaussian_nll(mu_g, log_g, actions)
        return {
            "loss": world + self.w_local * local + self.w_goal * goal,
            "world": world, "forward_mse": prediction_loss, "sigreg": regularizer,
            "copy_mse": F.mse_loss(now.detach().float(), nxt.detach().float()),
            "local": local, "goal": goal,
            "pred": pred, "mu_local": mu_l, "mu_goal": mu_g,
        }
