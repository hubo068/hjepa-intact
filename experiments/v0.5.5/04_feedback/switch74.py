"""Per-arm causal skill and phase estimator. No schedule after colour dispatch.

Supervision is the demonstration skill and within-skill-program index. A second
head learns the observed gap from pairs of held, regular or skipped observations.
At inference each arm can stay, advance, or skip one token. There is no elapsed
step input or advancement prior. A monotone constraint cannot recover a reversal.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SPAN = 54
SWITCH_SEED = 7401
SWITCH_STEPS = 1500


def colors(ids):
    return torch.where(ids > 0, 1 + (ids.long() - 1) // SPAN, 0)


def signals(robot, prev, ids, goals):
    # Local five-sample history, tracking errors, dispatch and current relation.
    n = len(robot)
    h = robot.float().view(n, 5, 2, 2, 7)
    cmd = prev.float().view(n, 5, 2, 7)
    obs, diff = h.unbind(2)
    x = torch.cat((obs, diff, cmd), -1).transpose(1, 2).flatten(2)
    target = goals.float()
    xy = obs[:, -1, :, :2] * x.new_tensor([.15, .26])
    rel = (xy.repeat(1, 1, 2) - target) * 5
    return torch.cat((x, target * 5, rel, F.one_hot(colors(ids), 4).float()), -1)


def pack(data):
    keys = ("robot", "prev", "ids", "goals")
    return [torch.as_tensor(data[k]).flatten(0, 1) for k in keys]


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 5*21 + 8 + 4
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.emission = nn.Sequential(nn.Linear(width, 192), nn.SiLU(), nn.Linear(192, 192),
                                      nn.SiLU(), nn.Linear(192, SPAN + 4))
        self.distance = nn.Sequential(nn.Linear(width, 96), nn.SiLU(),
                                      nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 3))

    def encode(self, x):
        return ((x - self.mu) / self.sd).clamp(-6, 6)


class Switch74:
    def __init__(self, path, device="cpu"):
        self.net = Observer()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.to(device).eval()
        self.reset()

    def reset(self):
        self.previous = None

    @torch.inference_mode()
    def update(self, robot, prev, ids, goals):
        color = colors(ids)
        active = color > 0
        x = self.net.encode(signals(robot, prev, ids, goals))
        emission = self.net.emission(x)
        phase, unit = emission[..., :SPAN], emission[..., SPAN:].argmax(-1) + 1
        phase0 = phase.argmax(-1)
        if self.previous is not None:
            old_color, last, old_unit, old = self.previous
            same = active & (old_color == color)
            choice = last[..., None] + torch.arange(3, device=ids.device)
            evidence = phase.gather(-1, choice.clamp_max(SPAN-1))
            motion = self.net.distance((x - old).abs())
            # No fixed penalty or preferred increment. Temper observation scores
            # to tolerate displacement from the demonstration path.
            joint = (motion + .25 * evidence).masked_fill(choice >= SPAN, float("-inf"))
            selected = last + joint.argmax(-1)
            phase0 = torch.where(same, selected, phase0)
            unit = torch.where(same, torch.maximum(old_unit, torch.minimum(old_unit + 1, unit)), unit)
        token = torch.where(active, 1 + (color-1)*SPAN + phase0, 0)
        unit = torch.where(active, unit, 0)
        self.previous = color, phase0, unit, x
        return token, unit


def train_switch(d, path):
    """Pairs are sampled strictly within one arm, trajectory and dispatch."""
    torch.manual_seed(SWITCH_SEED)
    x = signals(*pack(d)).view(*d["ids"].shape, -1)
    ids = torch.as_tensor(d["ids"]).long()
    skill = torch.as_tensor(d["skills"]).long()
    valid = ids > 0
    assert ((skill[valid] > 0) & (skill[valid] <= 4)).all()
    # The training trajectories use ordered labels. Exclude windows crossing
    # dispatch/reset boundaries. No use of skill IDs as policy inputs.
    paired = (valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
              & (colors(ids[:, 2:]) == colors(ids[:, :-2]))
              & (ids[:, 2:] - ids[:, 1:-1] == 1) & (ids[:, 1:-1] - ids[:, :-2] == 1))
    i, t, a = torch.where(paired)
    assert len(t) > 0
    t += 2
    net = Observer()
    net.mu.copy_(x[valid].mean(0))
    net.sd.copy_(x[valid].std(0).clamp_min(.03))
    x = net.encode(x)
    active = x[valid]
    phase = (ids[valid] - 1) % SPAN
    unit = skill[valid] - 1
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, SWITCH_STEPS, eta_min=.00005)
    for step in range(SWITCH_STEPS):
        j = torch.randint(len(active), (256,))
        obs = active[j]
        y = net.emission(obs + .02 * torch.randn_like(obs))
        p = torch.randint(len(t), (256,))
        gap = torch.randint(3, (256,))
        diff = x[i[p], t[p], a[p]] - x[i[p], t[p] - gap, a[p]]
        movement = net.distance((diff + .01*torch.randn_like(diff)).abs())
        loss = (F.cross_entropy(y[:, :SPAN], phase[j]) +
                F.cross_entropy(y[:, SPAN:], unit[j]) + F.cross_entropy(movement, gap))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        if step == 0:
            initial = float(grad)
        opt.step()
        sched.step()
    with Path(path).open("xb") as stream:
        torch.save(net.state_dict(), stream)
    return dict(seed=SWITCH_SEED, steps=SWITCH_STEPS, active=len(phase), gap_pairs=len(t),
                grad_first=initial, grad_last=float(grad), loss_last=float(loss.detach()))


@torch.inference_mode()
def score_switch(d, path):
    model = Switch74(path)
    robot, prev, ids, goals = [torch.as_tensor(d[k]) for k in ("robot", "prev", "ids", "goals")]
    skills = torch.as_tensor(d["skills"])
    tokens, units = zip(*(model.update(robot[:, j], prev[:, j], ids[:, j], goals[:, j])
                          for j in range(ids.shape[1])))
    tokens, units = torch.stack(tokens, 1), torch.stack(units, 1)
    active = ids > 0
    assert torch.equal(colors(ids), colors(tokens))
    same = (active[:, 1:] & (colors(ids[:, 1:]) == colors(ids[:, :-1])))
    diffs = (tokens[:, 1:] - tokens[:, :-1])[same]
    assert ((diffs >= 0) & (diffs <= 2)).all()
    return dict(active=int(active.sum()), phase_correct=int((tokens[active] == ids[active]).sum()),
                skills_correct=int((units[active] == skills[active]).sum()),
                steps=len(diffs), held=int((diffs == 0).sum()), skipped=int((diffs == 2).sum()),
                changed=int(((units[:, 1:] != units[:, :-1]) & same).sum()),
                target_changed=int(((skills[:, 1:] != skills[:, :-1]) & same).sum()))
