"""Post-primary exploration of individual inverse terms with Forward enabled.

Use the original training loop, warm weights, data draws and validation code.
Run once from the project root with a free GPU. No primary runs are modified.
"""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import fit62 as fit
from actor62 import INPUTS, Motion, gaussian_nll, sigreg
from evaluate62 import pair
import metrics62 as metrics
import triplet62 as T
import windows62 as W

HORIZONS = {"near5": "future", "far20": "long"}
ARMS = ("I10", "near5", "far20", "I11")
PLAN = Path("logs/v055_inverse_plan.json")


class OneInverse(Motion):
    def __init__(self, kind, horizon):
        super().__init__(kind)
        if kind != "shared" or horizon not in HORIZONS.values():
            raise ValueError((kind, horizon))
        self.horizon = horizon

    def objective(self, b, forward=True, inverse=True):
        if not (forward and inverse):
            raise ValueError("Requires common warm weights and Forward")
        mu, logs, z, h = self(**{k: b[k] for k in INPUTS})
        y = b["action"]
        direct = F.smooth_l1_loss(mu.float(), y) + .03 * gaussian_nll(mu, logs, y)
        reg = sigreg(z[:, None], projections=32)
        with torch.no_grad():
            def target(key):
                f = self.encoder.single(b[key+"_dino"], b[key+"_state"])
                return self.encoder.norm(f)
            future = target("future")
            goal = future if self.horizon == "future" else target("long")
        pred = self.control.predict(z[:, None], y[:, None])[:, 0]
        dynamics = F.mse_loss(pred.float(), future.float())
        inverse_mean, _ = self.distribution(z, goal-z, h, b["task"])
        if self.horizon == "future":
            aux = F.smooth_l1_loss(inverse_mean.float(), y)
        else:
            valid = b["long_valid"].float()
            err = F.smooth_l1_loss(inverse_mean.float(), y, reduction="none").mean((1, 2))
            aux = (err*valid).sum()/valid.sum().clamp_min(1.)
        parts = dict(direct=direct.detach(), reg=reg.detach(), forward=dynamics.detach(),
                     inverse=aux.detach())
        return direct + .1*reg + dynamics + aux, parts


def protocol():
    primary = T.read(Path("logs/v055_real_plan.json"))
    assert all(T.sha(Path("src")/f) == digest for f, digest in primary["source"].items())
    return dict(primary=T.sha(fit.DEST/"summary.json"), code=T.sha(Path(__file__)),
                data=T.sha(T.CACHE/"complete.json"), terms=HORIZONS, seeds=list(fit.SEEDS),
                warm={str(s): T.sha(fit.WEIGHTS/f"init_{s}.pt") for s in fit.SEEDS},
                score="Descriptive xyz only. Within 36 validation trajectories, average seeds first. "
                      "Report near5-I10, far20-I10, I11-far20, I11-near5 and interaction.")


def summarize():
    assert protocol() == T.read(PLAN)
    d, norm = W.load("val")
    keys = [tuple(k) for k in T.read(fit.DEST/"summary.json")["keys"]]
    out = {g: [] for g in ARMS}
    for s in fit.SEEDS:
        checks = set()
        for g in ARMS:
            name = f"{g}_{s}"
            p = fit.DEST/name
            r = T.read(p/"result.json")
            assert (r["group"], r["seed"], r["stage"]) == (g, s, 4)
            assert r["weights"] == T.sha(fit.WEIGHTS/(name+".pt"))
            assert r["pred"] == T.sha(p/"prediction.npz")
            assert r["init"] == T.sha(fit.WEIGHTS/f"init_{s}.pt")
            assert r["fw"] and r["inv"] == (g != "I10")
            checks.add((r["pre_actor"], r["draws"], r["cache"], r["updates"], r["batch"]))
            with np.load(p/"prediction.npz") as f:
                for k in ("task", "ep", "t"):
                    np.testing.assert_array_equal(f[k], d[k])
                assert metrics.scores(d, norm, f["pred"]) == r["rows"]
            xyz = {(v["task"], v["ep"]): v["xyz_mm"] for v in r["rows"]}
            assert sorted(xyz) == keys
            out[g].append([xyz[k] for k in keys])
        assert len(checks) == 1
    x = {g: np.asarray(rows).mean(0) for g, rows in out.items()}
    diffs = {a+"-"+b: x[a]-x[b] for a,b in
             [("near5","I10"), ("far20","I10"), ("I11","far20"), ("I11","near5")]}
    diffs["interaction"] = x["I11"] - x["far20"] - x["near5"] + x["I10"]
    return dict(by_seed={g: np.mean(v, axis=1).tolist() for g,v in out.items()},
                by_task={g: v.reshape(3,12).mean(1).tolist() for g,v in x.items()},
                contrasts={k: {n: w for n,w in pair(v).items() if n != "p"}
                           for k,v in diffs.items()}, protocol=T.sha(PLAN))


def run():
    if not PLAN.exists():
        with PLAN.open("x") as f:
            json.dump(protocol(), f, indent=2)
    assert T.read(PLAN) == protocol()
    for s in fit.SEEDS:
        for g,key in HORIZONS.items():
            if not (fit.DEST/f"{g}_{s}"/"result.json").is_file():
                with patch.object(fit, "Motion", lambda kind: OneInverse(kind, key)):
                    fit.run(g, s)
    result = summarize()
    with (fit.DEST/"inverse.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["by_seed"])


if __name__ == "__main__":
    run()
