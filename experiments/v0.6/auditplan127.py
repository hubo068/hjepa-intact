"""Local V0.6 receipt checks. No torch, remote access or blind examples.

This validates CPU replay receipts, not counterfactual labels, raw GPU weights
or an independently observed robot score. Rollouts have separate verifiers.
"""
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np


SEEDS = (3072, 3073)
FITS = ("H0", "HJ", "NoAction")
LOW = ("BC", "I11")
MODES = (*FITS, "Copy", "Permute", "Forced", "ZeroIntent")
SOURCE = "v056_fit122"
HIGH = "v06_fit127"


def _sha(s):
    return isinstance(s, str) and len(s) == 64 and all(x in "0123456789abcdef" for x in s)


def _n(x):
    return type(x) is int and x >= 0


def _m(x):
    return type(x) in (int, float) and x >= 0 and isfinite(x)


def _near(a, b):
    return isclose(a, b, rel_tol=2.e-5, abs_tol=2.e-6)


def _params(planner):
    # Linear, layer norm, activation, linear. No learned DINO or low-level weights.
    def mlp(a, b, c):
        return (a+3)*b + (b+1)*c
    if planner:
        return (mlp(334, 256, 128) + mlp(229, 256, 96) + mlp(232, 256, 96) +
                mlp(192, 128, 3) + 2*mlp(96, 96, 8))
    return (mlp(32, 64, 64) + 2*mlp(16, 128, 256) + mlp(4, 32, 32) +
            (800+3)*768 + (768+3)*384 + (384+1)*192)


def _terms(mode):
    if mode in LOW:
        return dict(action=1., latent=.05, anchor=.01)
    v = dict(success=1., risk=1., cost=.25, goal=1., relation=1.)
    if mode != "H0":
        v["latent"] = 1.
    return v


def _records(records, seed, counts):
    assert set(records) == set(FITS + LOW)
    assert counts["teach"] == 34 * 106 <= counts["train"] <= 70 * 106
    for group in (FITS, LOW):
        planner = group == FITS
        n = counts["train" if planner else "teach"]
        draws = np.random.default_rng(seed + 127).integers(n, size=(600,128), dtype=np.int64)
        expected = sha256(draws.tobytes()).hexdigest()
        assert len({records[k]["init"] for k in group}) == 1
        for mode in group:
            v = records[mode]
            assert v["mode"] == mode and (v["updates"], v["batch"], v["n"]) == (600, 128, n)
            assert v["draw"] == expected and v["parameters"] == _params(planner)
            assert _sha(v["init"]) and _sha(v["after"]) and v["init"] != v["after"]
            assert _m(v["seconds"]) and v["seconds"] > 0
            assert [r["step"] for r in v["logs"]] == [1, 300, 600]
            coeff = _terms(mode)
            for row in v["logs"]:
                assert _m(row["grad"]) and row["grad"] > 0
                assert set(row["terms"]) == set(coeff) and all(_m(x) for x in row["terms"].values())
                assert _m(row["loss"]) and _near(row["loss"], sum(
                    row["terms"][key]*weight for key,weight in coeff.items()))


def _prediction(name, row, valid):
    assert row["n"] == valid and _n(row["within_skill"]) and row["within_skill"] <= valid
    assert _n(row["successes"]) and row["successes"] <= valid
    assert _n(row["closed_losses"]) and row["closed_losses"] <= valid
    assert all(_m(row[k]) and row[k] <= 1 for k in ("brier", "risk_brier"))
    assert _m(row["cost_mae_mm"])
    for horizon in ("h5", "h20"):
        expected = {"rel_mm"} if name == "H0" else {"rel_mm", "mse", "copy"}
        assert set(row[horizon]) == expected and all(_m(x) for x in row[horizon].values())


def _actions(rows, active, baseline):
    assert set(rows) == set(MODES)
    reference = rows["HJ"]
    for name in MODES:
        u = rows[name]
        assert u["packets"] == 10*114 and u["n"] == active
        counts = u["active_counts"]
        assert len(counts) == 9 and all(_n(v) for v in counts) and sum(counts) == active
        assert _n(u["changed_choices"]) and u["changed_choices"] <= active
        assert len(u["mm_by_root"]) == 10 and all(_m(z) for z in u["mm_by_root"])
        assert _near(mean(u["mm_by_root"]), u["mm"])
        for k in ("mm","delta_mm","delta5_mm","delta_goal_mse","from_default_mm","from_default5_mm"):
            assert _m(u[k])
        # The same frozen executor, reference, 10 tapes and time unit are used.
        for dist, other in (("delta_mm",reference), ("from_default_mm",baseline)):
            assert abs(u["mm"]-other["mm"])-1.e-4 <= u[dist] <= u["mm"]+other["mm"]+1.e-4
        minimum = sum(abs(x-y) for x,y in zip(counts,reference["active_counts"])) // 2
        assert minimum <= u["changed_choices"]
        if name in ("Copy","NoAction","Forced"):
            assert counts == [active]+[0]*8
            assert u["changed_choices"] == active-reference["active_counts"][0]
        if name in ("HJ","ZeroIntent"):
            assert counts == reference["active_counts"] and u["changed_choices"] == 0
        if name == "HJ":
            assert u["delta_mm"] == u["delta5_mm"] == u["delta_goal_mse"] == 0.
    # Zero or adverse intervention effects are valid. Do not require sensitivity.


def _roots(meta):
    order = Random(650612).sample(range(72_000_000,78_000_000), 100)
    train, dev = order[:70], order[70:80]
    kept = meta["train_seeds"]
    assert len(kept) == 34 and meta["dev_seeds"] == dev
    assert [r for r in train if r in kept] == kept
    assert [r for r in train if r not in kept] == meta["excluded_train_seeds"]
    return dict(train=train, dev=dev, successful=kept)


def audit(out, c, plan, files):
    """Called by review121 after the authenticated archive and task chain checks."""
    from review88 import RUNS, result

    if not __debug__:
        raise ValueError("assertions required for receipt verification")
    assert plan["run_id"] == HIGH and out["unit"] == {"tests": True}
    assert plan["budget"] == {"cpu":4, "gpu_seconds":1800, "updates":6000}
    info = c["study"]
    assert info["seeds"] == c["budget_policy"]["seeds"] == list(SEEDS)
    assert info["groups"] == list(FITS) and info["actors"] == list(LOW)
    assert (info["steps"],info["batch"]) == (600,128)
    assert set(out["fit"]) == {"0","1"} and set(out["verify"]) == {"3072","3073"}
    assert out["verify"] == out["evaluate"]
    assert out["fit"]["0"]["sha"] != out["fit"]["1"]["sha"]
    directory = Path(__file__).parent
    for key in ("plan127", "test_plan127", "learn126", "dyn122", "robotdata91"):
        root = directory if key in ("plan127","test_plan127","learn126") else directory.parent/"v0.5.6"
        assert sha256((root/(key+".py")).read_bytes()).hexdigest() == files[f"src/{key}.py"]
    low = RUNS / "research" / SOURCE
    for rel in ("plan.json","state.json","attempts/fit/1/out/result.json","attempts/verify/1/out/result.json"):
        assert sha256((low/rel).read_bytes()).hexdigest() == files[f"runs/research/{SOURCE}/{rel}"]
    source_files = json.loads((low/"plan.json").read_bytes())["files"]
    cache = ["logs/v055c_design.json","cache/v055c/dino65.pt"]
    for tag in [f"train{i:02d}" for i in range(7)]+["dev"]:
        cache += [prefix+tag+"."+ext for prefix in ("cache/v055c/","cache/v055f/label_")
                  for ext in ("npz","json")]
    for key in cache:
        assert _sha(files[key]) and files[key] == source_files[key]
    locked = _roots(result(SOURCE,"pilot")["meta"])
    assert set(locked["train"]+locked["dev"]).isdisjoint(
        c["budget_policy"]["layouts"]+c["budget_policy"]["dev"])
    pilot = out["pilot"]["check"]
    assert pilot["seed"] == SEEDS[0] and pilot["split"] == locked
    assert pilot["successful_packets"] == 34*114
    assert 34*150 <= pilot["train_queries"] <= 70*150 and pilot["train_queries"] % 50 == 0
    assert 0 < pilot["dev_queries"] <= 10*150 and pilot["dev_queries"] % 50 == 0
    assert set(pilot["probes"]) == set(FITS + LOW)
    for name, row in pilot["probes"].items():
        assert _sha(row["init"])
        if name in FITS:
            assert set(row["terms"]) == set(_terms(name)) and all(_m(v) for v in row["terms"].values())
            flags = ("f1","f2","read","relation","desired")
        else:
            flags = ("u","short","long","network")
        assert all(_m(row[k]) and row[k] > 0 for k in flags)
    for family in (FITS, LOW):
        assert len({pilot["probes"][k]["init"] for k in family}) == 1
    low_fit, low_verify = result(SOURCE,"fit"), result(SOURCE)
    label_totals = set()
    for rank, seed in enumerate(SEEDS):
        fit = out["fit"][str(rank)]
        verify = out["verify"][str(seed)]
        assert fit["seed"] == verify["seed"] == seed
        assert fit["updates"] == verify["updates"] == 3000
        assert _sha(fit["sha"]) and fit["sha"] == verify["sha"]
        assert fit["split"] == verify["split"] == locked and _m(fit["seconds"]) and fit["seconds"] > 0
        _records(fit["records"], seed, verify["counts"])
        assert set(fit["actors"]) == set(verify["actions"]) == set(LOW)
        for low_name in LOW:
            tag = f"{low_name}_{seed}"
            assert fit["actors"][low_name] == low_fit[tag]["sha"] == files[f"weights/{SOURCE}/{tag}.pt"]
            _actions(verify["actions"][low_name], 54*(pilot["dev_queries"]//50), low_verify[tag])
        assert set(verify["predictions"]) == set(FITS)
        for name, r in verify["predictions"].items():
            _prediction(name, r, pilot["dev_queries"])
            label_totals.add((r["successes"],r["closed_losses"],r["within_skill"]))
    assert len(label_totals) == 1
    assert out["verify"]["3072"]["counts"] == out["verify"]["3073"]["counts"]
