"""First-packet goal interventions. Counterfactual TCP, before safety or physics.

The first cell letter selects the goal-conditioned network and the second
selects the Hand25 reference: R = original red, N = new condition.
"""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


CAPTURE = "runs/v055c_dev_capture"
LOCK = "logs/v055c_design.json"
CONDITIONS = ("green", "shift", "wait", "color")
CELLS = ("RR", "NR", "RN", "NN")


def inputs():
    return [LOCK, CAPTURE + "/config.json"] + [
        f"{CAPTURE}/{i}_{q:03}_0.jpg" for i in range(10) for q in range(1, 5)]


def _locate(frames, observer):
    """Reuse the native red dispatch twice, swapping detector rows, not pixels."""
    assert set(frames) == {1, 2, 3, 4}
    goals = []
    for order in ([0, 1, 2], [2, 1, 0]):
        v = observer.Vision()
        with patch.object(observer, "detect", lambda image: image[order]):
            v.step(0, None)  # Native detector starts at q=1.
            for q in range(1, 5):
                ids, skills, goal = v.step(q, frames[q])
        assert ids.tolist() == skills.tolist() == [0, int(v.targets[0])]
        goals.append(goal[1].astype(np.float32) if ids[1] else None)
    return goals


def prepare():
    """Only four front frames up to step 20. Preserve every failed detection."""
    import cv2
    import sensor65
    from sort04 import COLORS
    assert tuple(COLORS) == ("red", "yellow", "green") and sensor65.SPAN == 54
    assert tuple(sensor65.START) == (4, 32, 60)
    roots = json.loads(Path(LOCK).read_bytes())["seeds"]["dev"]
    job = json.loads((Path(CAPTURE)/"config.json").read_bytes())["job"]
    assert job["mode"] == "capture" and job["seeds"] == roots and len(set(roots)) == len(roots) == 10
    out = []
    for i, root in enumerate(roots):
        frames = {}
        for q in range(1, 5):
            raw = (Path(CAPTURE)/f"{i}_{q:03}_0.jpg").read_bytes()
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            frames[q] = sensor65.detect(bgr[:, :, ::-1])
            assert frames[q].shape == (3, 2, 3) and np.isfinite(frames[q]).all()
        red, green = _locate(frames, sensor65)
        out.append(dict(root=root, red=red, green=green))
    return out


def _condition(name, red, green):
    """Right-arm token, skill and pick/place XY. Keep elapsed dispatch time zero."""
    if red is None or (name == "green" and green is None):
        return None
    if name == "wait":
        return 0, 0, np.zeros_like(red)
    if name in ("green", "color"):
        return 109, 1, green if name == "green" else red
    assert name == "shift"
    dest = red.copy()
    dest[0] += .030 if red[0] < .149 else -.030
    assert .005 < dest[0] < .18
    return 1, 1, dest


def _delta(delta, direction):
    xy = delta[:, 7:9] * 1000.
    along = None if direction is None else xy @ direction
    return dict(xy_mm=float(np.linalg.norm(xy, axis=1).mean()),
                fifth_mm=float(np.linalg.norm(xy[-1])),
                along_mm=None if along is None else float(along.mean()),
                fifth_along_mm=None if along is None else float(along[-1]),
                jaw=float(abs(delta[-1, 13])),
                left_mm=float(np.linalg.norm(delta[:, :2], axis=1).mean()*1000.))


def _summary(rows):
    def avg(xs):
        values = [v for v in xs if v is not None]
        return float(np.mean(values)) if values else None
    out = dict(n=len(rows), target_mm=avg(r["target_mm"] for r in rows),
               latent_rms=avg(r["latent_rms"] for r in rows), cells={})
    for code in CELLS:
        values = [r["cells"][code] for r in rows]
        directions = [v["fifth_along_mm"] for v in values if v["fifth_along_mm"] is not None]
        out["cells"][code] = dict(
            {k: avg(v[k] for v in values) for k in _delta(np.zeros((5, 14)), None)},
            toward=sum(d > 0 for d in directions), directions=len(directions))
    return out


def measure(model, dev, prepared):
    """Use only the first packet from each [10,114,...] observation tensor.

    The four cells are paired per root. Direction denotes the projection
    onto the change of requested pick XY. Wait and color-only have no such
    direction. A positive projection measures sensitivity, not a successful pick.
    """
    import torch
    import robotdata91 as ds
    assert len(prepared) == 10 and not model.training
    x = {k: dev[k][:, 0].clone() for k in ds.INPUT}
    assert all(t.device.type == "cpu" and len(t) == 10 for t in x.values())
    roots = [r["root"] for r in prepared]
    valid = [r["red"] is not None for r in prepared]
    assert len(set(roots)) == 10
    assert x["ids"].tolist() == x["skills"].tolist() == [[0, int(ok)] for ok in valid]
    assert not x["goals"][:, 0].count_nonzero()
    for i, r in enumerate(prepared):
        np.testing.assert_array_equal(x["goals"][i, 1].numpy(),
                                      r["red"] if valid[i] else np.zeros(4))

    def components(obs):
        z = model.state(obs)
        g = model.target(z, obs)
        y, ref, mu = model.predict_packet(obs)
        correction = mu.reshape(-1, 5, 14)*model.norm_std + model.norm_mean
        torch.testing.assert_close(ref + correction, y)
        assert g.shape == (10, 192) and y.shape == (10, 5, 14)
        assert torch.isfinite(g).all() and torch.isfinite(y).all()
        return [u.double().numpy() for u in (g, correction, ref)]

    rows, groups = [], {}
    with torch.inference_mode():
        g, residual, base = components(x)
        for name in CONDITIONS:
            changed = {k: v.clone() for k, v in x.items()}
            cases = [_condition(name, r["red"], r["green"]) for r in prepared]
            for i, case in enumerate(cases):
                if case is not None:
                    token, skill, goal = case
                    changed["ids"][i, 1], changed["skills"][i, 1] = token, skill
                    changed["goals"][i, 1] = torch.from_numpy(goal)
            goal, correction, ref = components(changed)
            dr, db = correction - residual, ref - base
            np.testing.assert_allclose(db[:, :, :7], 0., atol=1e-7)
            changes = dict(RR=np.zeros_like(dr), NR=dr, RN=db, NN=dr+db)
            block = []
            for i, case in enumerate(cases):
                if case is None:
                    continue
                move = case[2][:2].astype(float) - prepared[i]["red"][:2]
                length = float(np.linalg.norm(move))
                unit = move / length if name in ("green", "shift") and length > 1e-6 else None
                block.append(dict(root=roots[i], condition=name, token=case[0], skill=case[1],
                    target_mm=None if name == "wait" else 1000.*length,
                    latent_rms=float(np.sqrt(np.mean((goal[i]-g[i])**2))),
                    cells={k: _delta(d[i], unit) for k, d in changes.items()}))
            rows.extend(block)
            groups[name] = _summary(block)
    out = dict(q=4, n=len(roots), roots=roots, red=sum(valid),
               green=sum(r["green"] is not None for r in prepared), paired=groups["green"]["n"],
               groups=groups, rows=rows)
    json.dumps(out, allow_nan=False)
    return out
