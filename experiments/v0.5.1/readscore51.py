"""Read-only post-run evaluation of V0.5.1 / V0.5.2 designated pickup probes.

Example: python src/readscore51.py runs/my_pick_probe
Outputs a JSON list of first-episode scores. Simulator centres are used only
after the run, never for inference. Distances use the measured arm for scoring,
and the *unprojected* actor predictions for the paired colour intervention.
"""
import json
from pathlib import Path

import numpy as np

from score51 import _tcp, pick_score


def direction(rows, centers, arm, color, swap, geometry=False):
    """Project the difference of two same-frame predictions onto the colour axis.

    Positive projection means that, all else equal, the actual input prediction
    is further toward its own brick than the alternative prediction. This is
    responsiveness, not proof of a successful pickup. Equal outputs count as
    zero, not positive. All q >= 4 after the shared warmup can contribute.
    """
    records = []
    invalid = degenerate = 0
    intended = 2-color if swap else color
    for row in rows:
        q = row["q"]
        if q < 4 or geometry or row.get("alt") is None:
            continue
        if color not in (0,2):
            raise ValueError("colour swap requires red and green")
        # 'x' can describe the unswapped request. 'actual_x' was fed to
        # worker51, which applies the nested channel masks before inference.
        x = np.asarray(row["actual_x"], dtype=float)
        if x.shape != (149,) or not np.isfinite(x).all():
            raise ValueError("malformed actual_x")
        if not np.array_equal(x[116:119], np.eye(3)[intended]):
            invalid += 1
            continue
        # q=4 is the observation immediately after step 20, not step 21.
        xy = centers[5*q-1, :, :2]
        axis = xy[intended]-xy[2-intended]
        length = np.linalg.norm(axis)
        if length < .001:
            degenerate += 1
            continue
        arrays = np.asarray([row["warped"], row["alt"]], dtype=float)
        if arrays.shape != (2,5,14) or not np.isfinite(arrays).all():
            raise ValueError("malformed colour predictions")
        cmds = arrays.reshape(2,5,2,7)[:,:,arm]
        points = _tcp(cmds.reshape(-1,7)).reshape(2,5,3)
        delta = (points[0,:,:2]-points[1,:,:2])*1000
        score = delta @ (axis/length)
        records.append((q, float(score[-1]), float(np.linalg.norm(delta[-1])),
                        float(score.mean()), row.get("stage")))
    def mean(vals):
        return float(np.mean(vals)) if vals else None
    return dict(direction_n=len(records), direction_invalid=invalid, direction_degenerate=degenerate,
                direction_mm=mean([r[1] for r in records]),
                direction_first_mm=records[0][1] if records else None,
                direction_first_q=records[0][0] if records else None,
                direction_rate=mean([r[1] > 0 for r in records]),
                change_mm=mean([r[2] for r in records]),
                direction_packet_mm=mean([r[3] for r in records]),
                direction_approach_mm=mean([r[1] for r in records if r[4] == "approach"]))


def score_run(folder):
    """Return one JSON-compatible dictionary per slot, in slot order."""
    folder = Path(folder)
    cfg = json.loads((folder/"config.json").read_text())
    results = json.loads((folder/"results.json").read_text())
    if cfg["mode"] == "bounded" or not results or len(results) != len(cfg["seeds"]):
        raise ValueError(f"expected a complete designated pickup batch at {folder}")
    xyz = np.load(folder/"centers.npy", allow_pickle=False)
    measured = np.load(folder/"measured.npy",allow_pickle=False) if (folder/"measured.npy").exists() else None
    if (xyz.shape != (len(xyz),len(results),3,3) or len(xyz)%5
            or not np.isfinite(xyz).all()):
        raise ValueError("invalid physics history")
    traces = [[] for _ in results]
    with (folder/"trace.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            i = row["i"]
            if i not in range(len(results)) or row["q"] != len(traces[i]):
                raise ValueError("out-of-order packet")
            traces[i].append(row)
    scores = []
    for i, (result, rows) in enumerate(zip(results, traces)):
        if (result["i"] != i or result["seed"] != cfg["seeds"][i]
                or result["steps"] != len(xyz) or result["steps"] != len(rows)*5
                or not result["probe"]):
            raise ValueError(f"slot {i} incomplete, reset, or mismatched")
        a, c = int(result["arm"]), int(result["target"])
        state = [r["obs"] for r in rows]
        sent = [r["sent"] for r in rows]
        item = pick_score(xyz[:,i],state,sent,a,c,centers=True,
                          measured_steps=None if measured is None else measured[:,i])
        swap = bool(cfg.get("swap", False))
        item.update(run=folder.name, method=cfg["method"], mode=cfg["mode"], i=i,
                    seed=result["seed"], swap=swap, steps=result["steps"])
        item.update(direction(rows, xyz[:,i], a, c, swap, cfg["method"]=="geometry"))
        scores.append(item)
    return scores


if __name__ == "__main__":
    import sys
    if len(sys.argv) <= 1:
        raise SystemExit("usage: readscore51.py PICK_RUN_DIR [...]")
    print(json.dumps([r for folder in sys.argv[1:] for r in score_run(folder)],
                     indent=2, allow_nan=False))
