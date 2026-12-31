"""Read-only development diagnostics for the frozen 15-step goal studies.

The time partition uses the three issued packets at t, t+1, t+2. The
observation at t+3 is available before the next action. No label or future
sample is consulted until both candidate packets have been computed.
"""
import json
from math import fsum, sqrt


def partition(ids, skills):
    """Do not let a change on the other arm or a brief return go unnoticed."""
    import torch
    if ids.shape != skills.shape or ids.ndim != 3 or ids.shape[2] != 2 or ids.size(1) < 4:
        raise ValueError("expected joint packet histories")
    active = ids.gt(0).any(-1)
    # 0 = idle. Compare colour, not the within-assignment packet counter.
    signature = torch.cat([(ids+53)//54, skills], dim=-1)
    edge = signature[:, 1:].ne(signature[:, :-1]).any(-1)
    tail = torch.zeros_like(active)
    tail[:, -3:] = True
    cross = torch.zeros_like(active)
    cross[:, :-3] = edge[:, :-2] | edge[:, 1:-1]
    return dict(all=torch.ones_like(active), same=active & ~(tail | cross),
                cross=active & cross, idle=~(active | tail), tail=tail)


def _labels(b, same):
    """Independent readout of objects68 +5 at t+2, aligned to +15 at t."""
    # Keep t=0..T-4, exclude t=T-3 with no observed hidden-state teacher.
    xyz = b["object_future"][:, 2:-1, :, 0, :]
    hold = b["object_hold"][:, 2:-1, :, 0].bool()
    valid = same[:, :-3, None] & b["ids"][:, :-3].gt(0)
    valid &= b["object_valid"][:, 2:-1, :, 0].bool()
    teaching = b["teach"].bool().all(-1)
    taught = (teaching[:, :-3] & teaching[:, 1:-2] & teaching[:, 2:-1])[:, :, None]
    return xyz, hold, dict(all=valid, taught=valid & taught, other=valid & ~taught)


def _actions(mask, err, alt, move, latent):
    n = int(mask.sum())
    def avg(values):
        return float(values[mask].double().mean()) if n else None
    normal, permuted = avg(err), avg(alt)
    return dict(n=n, mm=normal, last=avg(err[:, -1]), rolled_mm=permuted,
                delta_mm=permuted-normal if n else None, move_mm=avg(move),
                latent_rms=sqrt(avg(latent.double().square())) if n else None)


def _relations(mask, distances, est, truth):
    n = int(mask.sum())
    sample = distances[mask].double()
    p, y = est[mask], truth[mask]
    return dict(n=n, xyz_mm=float(sample[:, 0].mean()) if n else None,
                relative_mm=float(sample[:, 1].mean()) if n else None,
                tp=int((p & y).sum()), fp=int((p & ~y).sum()),
                fn=int((~p & y).sum()), tn=int((~p & ~y).sum()))


def aggregate(rows):
    """Pooled means. Weight by packets for actions, active arm-packets for objects."""
    def reduce(cells):
        n = sum(c["n"] for c in cells)
        out = {"n":n}
        for k in cells[0]:
            if k == "n":
                continue
            if k in ("tp", "fp", "fn", "tn"):
                out[k] = sum(c[k] for c in cells)
            elif n:
                power = 2 if k == "latent_rms" else 1
                v = fsum(c[k]**power*c["n"] for c in cells if c["n"])/n
                out[k] = sqrt(v) if power == 2 else v
            else:
                out[k] = None
        return out
    if not rows or len({r["root"] for r in rows}) != len(rows):
        raise ValueError("missing rows or duplicate roots")
    out = {}
    for name in ("action", "relation"):
        if all(row[name] is None for row in rows):
            out[name] = None
        else:
            out[name] = {k:reduce([row[name][k] for row in rows]) for k in rows[0][name]}
    a = out["action"]
    assert a["all"]["n"] == sum(cell["n"] for key,cell in a.items() if key!="all")
    rel = out["relation"]
    if rel is not None:
        for k in ("n", "tp", "fp", "fn", "tn"):
            assert rel["all"][k] == rel["other"][k]+rel["taught"][k]
        for cell in rel.values():
            assert cell["n"] == sum(cell[k] for k in ("tp", "fp", "fn", "tn"))
    return out


def evaluate(m, b):
    """One frozen model and the ten CPU development roots in their original order."""
    import torch
    from robotdata91 import INPUT
    assert not m.training and m.name in ("C101", "G3", "G4", "G5", "G6")
    assert all(b[k].shape[:2] == (10, 114) and b[k].device.type == "cpu" for k in INPUT)
    with torch.inference_mode():
        x = {k:b[k].flatten(0, 1) for k in INPUT}
        # Rotation within packet index keeps both arm assignments unchanged.
        for k in ("ids", "skills"):
            assert torch.equal(b[k], b[k].roll(1, 0)), "incompatible task assignments"
        original, ref, mu = m.predict_packet(x)
        z = m.state(x)
        goal = m.target(z, x)
        changed = m.target(z, dict(x, goals=b["goals"].roll(1, 0).flatten(0, 1)))
        core = (m if m.name == "C101" else m.base).core
        history = core.action_encoder(x["prev"].flatten(-2)[:, None])[:, 0]
        actor = core.intent_actor.action_mean
        torch.testing.assert_close(actor(z, goal-z, history), mu)
        # Do not call reference() with the changed coordinates.
        alt_mu = actor(z, changed-z, history)
        altered = ref+(alt_mu.reshape_as(ref)*m.norm_std+m.norm_mean)
        assert original.shape == altered.shape == (1140, 5, 14)
        assert torch.isfinite(altered).all() and torch.isfinite(original).all()
        latent = (changed-goal).reshape(10, 114, 192)
        raw = None
        if m.name in ("G5", "G6"):
            raw = m.relation(goal).reshape(10, 114, 2, 7)[:, :-3]
            assert torch.isfinite(raw).all()

        # Labels and temporal partitions may only be used below this line.
        def distance(a):
            return a.reshape(10, 114, 5, 2, 7)[..., :3].norm(dim=-1)*1000.
        baseline = b["y"].flatten(0, 1)
        err, alt = distance(original-baseline), distance(altered-baseline)
        move = distance(altered-original)[:, :, -1]
        cut = partition(b["ids"], b["skills"])
        if raw is not None:
            xyz, truth, masks = _labels(b, cut["same"])
            scale = raw.new_tensor([.15, .26, .16]*2)
            distances = (raw[..., :6]*scale-xyz).unflatten(-1, (2, 3)).norm(dim=-1)*1000.
            est = raw[..., 6] >= 0  # sigmoid(logit) >= .5
        rows = []
        for i in range(10):
            acts = {k:_actions(mask[i], err[i], alt[i], move[i], latent[i]) for k,mask in cut.items()}
            obj = None if raw is None else {
                k:_relations(mask[i], distances[i], est[i], truth[i]) for k,mask in masks.items()}
            rows.append(dict(root=i, action=acts, relation=obj))
    data = dict(rows=rows, summary=aggregate(rows))
    json.dumps(data, allow_nan=False)
    return data
