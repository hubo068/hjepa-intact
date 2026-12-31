"""One-arm coordinate sweeps on fixed observations, without physics or future labels.

Rows index dev roots and packets from zero (packet 0 is q=4). Distances are
the half difference of +10 and -10 mm outputs, before the safety projection.
"""
from collections import defaultdict

import torch
import robotdata91 as ds

COLORS = ("red", "yellow", "green")
STEP = .010
FIELDS = ("net", "ref", "total")


def cases(dev):
    ids, skills, goals = (dev[k] for k in ("ids", "skills", "goals"))
    assert ids.shape == skills.shape == (10, 114, 2) and goals.shape == (10, 114, 2, 4)
    assert (ids >= 0).all() and torch.equal(ids == 0, skills == 0)
    assert torch.isfinite(goals).all()
    active = ids.nonzero().tolist()
    valid, skipped = [], []
    for i, t, a in active:
        c, u = divmod(int(ids[i, t, a])-1, 54)
        skill = int(skills[i, t, a])
        assert c < 3 and a == int(c != 1) and t == (0, 28, 56)[c]+u
        assert skill == (1 if u < 23 else 2 if u < 32 else 3 if u < 39 else 4)
        for j in range(4):
            row = dict(root=i, packet=t, arm=a, color=COLORS[c], skill=skill,
                       channel="block" if j < 2 else "paper", axis="xy"[j % 2])
            # sensor65.Vision has a workspace check for the block only.
            # Reject the entire axis pair, never clip or switch to one side.
            if j < 2:
                lo, hi = ((.005, .18), (-.61, .08))[j]
                x = goals[i, t, a, j]
                assert lo < float(x) < hi
                if not (lo < float(x-STEP) and float(x+STEP) < hi):
                    skipped.append(dict(row, reason="block_workspace"))
                    continue
            valid.append((i, t, a, j, row))
    return valid, skipped, len(active)


def summarize(rows):
    """Pooled axes per color and skill. These are descriptive arm-packet-axis counts."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["color"], row["skill"], row["channel"]].append(row)
    out = []
    for (color, skill, channel), items in sorted(groups.items()):
        fields = ["latent_rms", *(k+s for k in FIELDS for s in ("_mm", "_xyz_mm"))]
        data = {key: sum(r[key] for r in items)/len(items) for key in fields}
        data.update({k+"_positive": sum(r[k+"_mm"] > 0 for r in items) for k in FIELDS})
        out.append(dict(color=color, skill=skill, channel=channel, n=len(items), **data))
    return out


@torch.inference_mode()
def evaluate(m, dev):
    """Only ds.INPUT. Inactive arms do not get targets. No feedback from changed commands."""
    assert not m.training and set(dev) == set(ds.INPUT)
    assert all(x.device.type == "cpu" and x.shape[:2] == (10, 114) for x in dev.values())
    valid, skipped, active = cases(dev)
    rows = []
    for start in range(0, len(valid), 256):
        batch = valid[start:start+256]
        i, t, a, j = torch.tensor([r[:4] for r in batch]).T
        k = torch.arange(len(batch))
        x = {name: value[i, t].repeat_interleave(2, dim=0) for name, value in dev.items()}
        x["goals"][2*k, a, j] += STEP
        x["goals"][2*k+1, a, j] -= STEP
        # Same deployed actor on both sides. Subtract before adding the common
        # residual mean to avoid cancellation in a much larger absolute TCP.
        g = m.target(m.state(x), x)
        y, ref, mu = m.predict_packet(x)
        assert g.shape == (2*len(batch), 192) and y.shape == (2*len(batch), 5, 14)
        torch.testing.assert_close(y, ref + (mu.reshape_as(y)*m.norm_std + m.norm_mean))
        assert torch.isfinite(g).all() and torch.isfinite(y).all()

        def half(v):
            return (v[::2].double()-v[1::2].double())*.5

        latent = half(g).square().mean(-1).sqrt().tolist()
        net = half(mu.reshape_as(y)[:, -1])*m.norm_std.double()
        prior = half(ref[:, -1])
        torch.testing.assert_close(net+prior, half(y[:, -1]), atol=1.e-6, rtol=1.e-6)
        for p, value in zip(FIELDS, (net, prior, net+prior)):
            xyz = value.reshape(-1, 2, 7)[k, a, :3]*1000.
            along = xyz[k, j % 2].tolist()
            norm = xyz.norm(dim=-1).tolist()
            for r, (_, _, _, _, row) in enumerate(batch):
                row[p+"_mm"] = along[r]
                row[p+"_xyz_mm"] = norm[r]
        rows.extend(dict(item[-1], latent_rms=v) for item, v in zip(batch, latent))
    assert len(rows)+len(skipped) == active*4
    counts = dict(active=active, attempts=active*4, valid=len(rows), skipped=len(skipped))
    return dict(counts=counts, rows=rows, skipped=skipped, groups=summarize(rows))
