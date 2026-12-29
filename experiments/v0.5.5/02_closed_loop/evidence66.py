"""Secondary checks only. Never used by fitting, deployment or primary tests."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

COLORS = ("red", "yellow", "green")
ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CACHE = RUNS / "v055d_evidence"
OBS = ("ids", "skills", "goals", "robot", "prev", "views")


def load(path):
    return json.loads(path.read_text())


def uninterrupted(proof, first, raised):
    """First 5-frame proof, then every sample through prescribed end of carry."""
    if proof is None:
        return False
    start = proof - first - 4
    if not 0 <= start < len(raised):
        raise ValueError("proof outside window")
    return bool(len(raised) - start >= 30 and raised[start:].all())


def detail(row, arm, obj, names, goals, req, cmd, affine):
    from motion64 import xyz, _tcp
    from sensor65 import tcp
    req, cmd = tcp(req).reshape(570, 2, 7), tcp(cmd).reshape(570, 2, 7)
    ref = affine.reshape(570, 2, 7)
    out = {}
    for i, c in enumerate(COLORS):
        p = row["pieces"][c]
        a = int(i != 1)
        hand = arm[:, a*7:a*7+7]
        block = xyz(obj[:, names.index(c+"_brick")], .020)
        tip = _tcp(hand)
        offset = 20 + 140*i
        lo, hi = offset + 70, offset + 160
        z = (block[:, 2] - block[19, 2])*1000
        gap = np.linalg.norm(block-tip, axis=1)*1000
        held = (gap < 40.) & (z >= 20.) & (hand[:, 6] < 3.2)
        ok = uninterrupted(p["first_proof"], lo+1, held[lo:hi])
        # XY discrepancies relative to the block just before the new dispatch.
        center = block[offset-1, :2]
        def err(x):
            return float(np.linalg.norm(x[:2]-center)*1000)
        k = offset+54
        out[c] = dict(steady=ok, proof=p["first_proof"] is not None,
                      goal_mm=err(goals[i*28, a, :2]) if p["target"] else None,
                      reference_mm=err(ref[k-20, a]), request_mm=err(req[k-20, a]),
                      sent_mm=err(cmd[k-20, a]), measured_mm=err(tip[k]),
                      pick_z=p["end_pickup_mm"], carry_z=float(z[hi-1]))
    return out


def evaluate(job, first):
    from pick51 import project
    from baseline62 import digest
    from audit66 import OUT
    folder = RUNS / job["run"]
    cfg = load(folder / "config.json")
    record = load(OUT / (job["run"]+".json"))
    assert cfg["job"] == job
    differences = {}
    with np.load(folder/"deployed.npz") as f:
        req, sent, goals, ref = (f[k] for k in ("decoded", "sent", "goals", "affine"))
        for k in OBS:
            diff = np.abs(f[k][:, 0].astype(float)-first[k])
            differences[k] = float(diff.max())
    with np.load(folder/"state.npz") as f:
        arms, objects, prefix = f["arm"], f["objects"], f["commands"][19]
    log = [json.loads(line) for line in (folder/"trace.jsonl").read_text().splitlines()]
    assert len(log) == 1180
    rows = []
    for i, row in enumerate(record["rows"]):
        assert job["seeds"][i] == row["seed"]
        last = prefix[i].copy()
        reasons = Counter()
        for q in range(114):
            action, flags = project(last, req[i, q])
            np.testing.assert_allclose(action, sent[i, q], atol=1.e-7, rtol=0.)
            last = action[-1]
            m = log[(q+4)*10+i]
            assert (m["q"], m["i"], m["safe"]) == (q+4, i, flags)
            for step in flags:
                reasons.update(set(step))
        added = detail(row, arms[:, i], objects[:, i], cfg["objects"], goals[i], req[i], sent[i], ref[i])
        rows.append(dict(seed=row["seed"], group=row["group"], training=row["training"],
                         reasons=dict(reasons), colors=added))
    return dict(rows=rows, first=differences, files={f:digest(folder/f) for f in
                ("deployed.npz", "trace.jsonl", "state.npz")}, script=digest(Path(__file__)))


def dev():
    rows = load(ROOT/"cache/v055c/dev.json")["rows"]
    with np.load(ROOT/"cache/v055c/dev.npz") as f:
        target = f["y"][:, 70:88, :, 7:10]
    out = {r["seed"]:{"empty":r["pieces"]["green"]["empty"]} for r in rows}
    for name in load(RUNS/"v055c_models/summary.json"):
        with np.load(RUNS/"v055c_models"/name/"dev.npz") as f:
            pred = f["pred"].reshape(10,114,5,14)[:,70:88,:,7:10]
        error = np.linalg.norm(pred-target, axis=-1).mean((1,2))*1000.
        for r, v in zip(rows, error):
            out[r["seed"]][name] = float(v)
    return out


def audit(final):
    from baseline62 import save, digest
    from audit66 import PLAN, OUT
    CACHE.mkdir(exist_ok=True)
    jobs = load(PLAN)["batches"]
    refs = {}
    all_rows = []
    mx = {k:0. for k in OBS}
    for job in jobs:
        name = job["run"]
        if not (OUT/(name+".json")).is_file():
            if final:
                raise RuntimeError("incomplete primary analysis")
            continue
        panel = job["panel"]
        if panel not in refs:
            with np.load(RUNS/name/"deployed.npz") as f:
                refs[panel] = {k:f[k][:, 0].astype(float) for k in OBS}
        dst = CACHE / (name+".json")
        if not dst.exists():
            save(dst, evaluate(job, refs[panel]))
        stat = load(dst)
        assert stat["script"] == digest(Path(__file__))
        if final:
            assert all(digest(RUNS/name/k)==v for k,v in stat["files"].items())
        for k, v in stat["first"].items():
            mx[k] = max(mx[k], v)
        all_rows.extend(stat["rows"])
    print("audited", len(all_rows), mx)
    if final:
        assert len(all_rows) == 480
        assert len({(r["seed"],r["training"],r["group"]) for r in all_rows}) == 480
        save(CACHE/"evidence.json", dict(rows=all_rows, initial_max=mx, dev_green=dev()))


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        print(dev()[76579755])
    else:
        audit(sys.argv[1] == "final")
