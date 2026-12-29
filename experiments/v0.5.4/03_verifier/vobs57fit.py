"""CPU-only fit. This script accepts no input path and only reads dev.jsonl."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

import fitver55
import vobs57 as V

DEV = Path("cache/v53d/dev.jsonl")
PLAN = Path("logs/v53d_plan.json")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, x):
    with p.open("x") as f:
        json.dump(x, f, indent=1, allow_nan=False)
        f.write("\n")


def table(p, rows):
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_panel(records, parts):
    plan = V.load(PLAN)["split"]
    all_ids = sum(plan.values(), [])
    assert len(all_ids) == len(set(all_ids))
    cells = {(k, s, a) for k in parts for s in plan[k] for a in (7, 10)}
    assert len(records) == len(cells)
    assert {(r["split"], r["seed"], r["A"]) for r in records} == cells
    for r in records:
        first = r["first"]
        assert first["start"] == 4 and first["end"] == 4 + r["A"] + 26
        assert V.sequence(first["frames"]).shape == (r["A"] + 27, 29)
        assert first["truth"] in V.CLASSES and type(first["ok"]) is bool


def check_old(first, frozen):
    score, p = frozen.raw(first["frames"], "Old")
    np.testing.assert_allclose(p, [first["prob"][k] for k in V.CLASSES], rtol=0, atol=1e-8)
    assert first["pred"] == V.CLASSES[int(p.argmax())]


def thresholds(frozen, val, key):
    raw = [frozen.raw(r["first"]["frames"], key) for r in val]
    p = np.array([s[0] for s in raw])
    y = np.array([r["first"]["ok"] for r in val], float)
    decision = (np.array([x[1].argmax() == 0 for x in raw]) if key in ("Old", "Refit")
                else p >= .5)
    def nll(t):
        v = V.calibrate(p, t)
        return -np.mean(y * np.log(v) + (1 - y) * np.log1p(-v))
    t = min([.75, 1., 1.25, 1.5, 2., 3.], key=nll)
    q = V.calibrate(p, t)
    confidence = np.where(decision, q, 1 - q)
    cut = float(np.sort(confidence)[len(p) - int(np.ceil(.90 * len(p)))])
    return dict(temp=t, cut=cut, raw_brier=float(((p - y)**2).mean()),
                brier=float(((q - y)**2).mean()), nll=float(nll(t)))


def main():
    t = time.time()
    torch.use_deterministic_algorithms(True)
    all_rows = [json.loads(line) for line in DEV.open()]
    verify_panel(all_rows, ["train", "val"])
    tr, val = ([r for r in all_rows if r["split"] == k] for k in ("train", "val"))
    assert (len(tr), len(val)) == (160, 40)
    seq = [r["first"]["frames"] for r in tr]
    target = np.array([r["first"]["ok"] for r in tr])
    truth = np.array([V.CLASSES.index(r["first"]["truth"]) for r in tr])
    V.OUT.mkdir(parents=True, exist_ok=False)
    V.ROOT.mkdir(parents=True, exist_ok=False)
    write(V.ROOT / "refit.json", fitver55.fit(np.stack([V.old.features(f) for f in seq]), truth))
    low = V.fit_low(seq, target)
    write(V.ROOT / "low.json", low)
    stats = dict(train=Counter(r["first"]["truth"] for r in tr),
                 val=Counter(r["first"]["truth"] for r in val),
                 low_n=low["n"], low_ok=low["positive"], version=torch.__version__,
                 parameters=sum(p.numel() for p in V.Observer().parameters()),
                 seed=V.SEEDS, epochs=V.EPOCHS, history={})
    for key in V.GROUPS:
        artifact = V.fit_group(seq, target, truth, key)
        torch.save(artifact, V.ROOT / f"{key}.pt")
        stats["history"][key] = [c["trace"] for c in artifact["checkpoints"]]
        print(key, round(time.time() - t, 1), flush=True)
    observer = V.Frozen()
    for r in all_rows:
        check_old(r["first"], observer)
    calibration = {}
    predictions = []
    for key in V.NAMES:
        c = thresholds(observer, val, key)
        calibration[key] = c
        for r in val:
            f = r["first"]
            pred = V.predict(observer, f["frames"], key, c)
            predictions.append(dict(group=key, seed=r["seed"], A=r["A"], ok=f["ok"],
                                 truth=f["truth"], hand_mm=f["frames"][-1][0],
                                 **{k: v for k, v in pred.items() if k != "status"}))
        rows = [r for r in predictions if r["group"] == key]
        print(key, "false accept", sum(r["hold"] and not r["ok"] for r in rows),
              "false intervention", sum(r["ok"] and not r["hold"] for r in rows),
              "classified", sum(r["truth"] == r["state"] for r in rows),
              "abstain", sum(r["unknown"] for r in rows), "Brier", round(c["brier"], 3))
    write(V.ROOT / "calibration.json", calibration)
    write(V.OUT / "training.json", stats)
    table(V.OUT / "validation.csv", predictions)
    write(V.OUT / "development_manifest.json", {str(p): sha(p) for p in [
        DEV, PLAN, Path("weights/v53b/adapted.json"), Path("src/vobs57.py"),
        Path("src/vobs57fit.py"), Path("src/verifier55.py"), Path("src/fitver55.py"),
        V.OUT / "training.json", V.OUT / "validation.csv", *sorted(V.ROOT.iterdir())]})
    print("DEV_COMPLETE", round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    main()
