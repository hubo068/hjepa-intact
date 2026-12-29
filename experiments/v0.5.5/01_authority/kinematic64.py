"""Post hoc check of position-only extrapolation. No weights, pixels, tasks or future inputs."""
import json
from pathlib import Path

import numpy as np

import metrics62
import windows62 as W


def extrapolate(s0, history, horizon):
    """history lists measurements t-5 through t-1. Repeat rotation and jaw."""
    if horizon not in (1, 5):
        raise ValueError(horizon)
    v = np.zeros_like(s0, dtype=float)
    ix = [0,1,2,7,8,9]
    v[:, ix] = (s0[:,ix] - history[:,-horizon,ix])/horizon
    return s0[:,None,:] + v[:,None,:]*np.arange(1,6)[None,:,None]


def run():
    d, norm = W.load("val")
    hist = W.decode(d["s0"],d["history"]*norm["astd"]+norm["am"])
    result = {}
    for lag in (1,5):
        poses = extrapolate(d["s0"], hist, lag)
        y = (W.encode(d["s0"],poses)-norm["am"])/norm["astd"]
        rows = metrics62.scores(d,norm,y)
        assert len(rows) == 36
        task = [{k: float(np.mean([r[k] for r in rows if r["task"] == t]))
                 for k in ("xyz_mm","end_mm","moving_mm")} for t in range(3)]
        result[str(lag)] = dict(roots=rows,task=task,mean_mm=float(np.mean([r["xyz_mm"] for r in rows])))
        print(lag, task, result[str(lag)]["mean_mm"])
    return result


if __name__ == "__main__":
    scores = run()
    with Path("runs/v055_offline/kinematic.json").open("x") as f:
        json.dump(scores,f,indent=2,allow_nan=False)
