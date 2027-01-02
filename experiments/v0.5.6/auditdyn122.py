"""Local verification of the VIII training receipts without loading torch or model weights."""
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

import numpy as np

FIT = "v056_fit122"
SEEDS = (3072, 3073)
GROUPS = ("BC", "I00", "I10", "I01", "I11")
FIELDS = ("actor_off", "zero_intent", "permute_goal", "shift_latent", "shift_full")


def expected_samples(seed):
    # Independently count ground-truth +3 labels without index clipping.
    rng = np.random.default_rng(seed+9241)
    roots = rng.integers(0, 34, size=(1200,16), dtype=np.int64)
    starts = rng.integers(0, 107, size=(1200,16), dtype=np.int64)
    ix = np.stack((roots, starts), axis=-1)
    valid = np.sum(starts[...,None] + np.arange(7) + 3 < 114)
    return sha256(ix.tobytes()).hexdigest(), int(valid)


def _sha(v):
    return isinstance(v,str) and len(v) == 64 and all(x in "0123456789abcdef" for x in v)


def _finite(v):
    return isfinite(v) and v >= 0.


def _terms(g):
    terms = {"goal":1.}
    if g != "BC":
        terms.update(adapter=.05, sig=.02)
    if g in ("I10","I11"):
        terms["forward"] = .1
    if g in ("I01","I11"):
        terms["local"] = .1
    return terms


def _branches(g, branches, inverse):
    terms = _terms(g)
    assert set(branches) == set(terms).intersection(("goal","local","forward"))
    for label, parts in branches.items():
        assert set(parts) == {"actor","goal","action","observation","camera","forward"}
        assert all(_finite(x) for x in parts.values())
        assert parts["camera"] > 0 and parts["observation"] > 0
        assert (parts["actor"] > 0) == (label != "forward")
        assert (parts["goal"] > 0) == (label == "goal")
        assert (parts["forward"] > 0) == (label == "forward")
        if label != "forward":
            assert parts["action"] > 0
    if "local" not in terms:
        assert inverse is None
    else:
        assert inverse["visual"] and inverse["views_l1"] > 0
        assert all(inverse[k] == 0 for k in ("measured_l1","tracking_l1","prev_l1","perturb_loss"))


def _eval(g,v):
    assert len(v["by_root"]) == 10 and len(v["per_hand"]) == 2
    assert all(_finite(n) for n in v["by_root"]+v["per_hand"])
    for x in (v["by_root"], v["per_hand"]):
        assert isclose(mean(x), v["mm"], rel_tol=1.e-5, abs_tol=1.e-5)
    assert all(_finite(v[k]) for k in ("mm","last","jaw","close_z_mm","hold_mm"))
    assert (v["n_close"],v["n_hold"]) == (267,3488)
    assert set(v["intervention"]) == set(FIELDS)
    for r in v["intervention"].values():
        assert len(r["each_hand"]) == 2 and all(_finite(x) for x in r["each_hand"])
        assert all(_finite(r[k]) for k in ("mm","fifth","jaw"))
        assert isclose(mean(r["each_hand"]),r["mm"],rel_tol=1.e-5,abs_tol=1.e-5)
    _branches(g,v["branch_gradients"],v["inverse"])


def audit_fit(out,c,plan,files):
    from review88 import result
    assert __debug__ and plan["run_id"] == FIT and out["unit"] == {"tests":True}
    assert plan["budget"] == {"updates":12000, "gpu_seconds":3600, "cpu":4}
    assert c["seeds"] == list(SEEDS) and c["groups"] == list(GROUPS)
    assert c["alpha"] == .125 and (c["steps"],c["batch"]) == (1200,16)
    assert c["budget_policy"]["seeds"] == c["seeds"]
    for script in ("dyn122.py","fitdyn122.py","test_dyn122.py","dyn116.py","protocol121.py"):
        assert sha256(Path(__file__).with_name(script).read_bytes()).hexdigest() == files["src/"+script]
    keys = [(g,s) for s in SEEDS for g in GROUPS]
    assert c["training"] == [f"{g}_{s}" for g,s in keys]
    pilot, trained, verify = out["pilot"], out["fit"], out["verify"]
    assert out["evaluate"] == verify and set(trained) == set(verify) == set(c["training"])
    assert len({r["sha"] for r in trained.values()}) == 10
    assert pilot["meta"] == result("v056_fit92","pilot")["meta"]
    assert len(pilot["meta"]["train_seeds"]) == 34 and len(pilot["meta"]["dev_seeds"]) == 10
    assert pilot["stats"]["0.125"] == result("v056_fit116","pilot")["stats"]["0.125"]
    probes = pilot["probes"]
    assert set(probes) == set(GROUPS)
    assert len({p["linear_flops_per_packet"] for p in probes.values()}) == 1
    for g,p in probes.items():
        assert p["init"] == trained[g+"_3072"]["init"]
        assert p["goal_input_l1"] > 0 and all(p[k] > 0 for k in ("linear_flops_per_packet","linear_flops_per_batch"))
        assert set(p["terms"]) == set(_terms(g))
        _branches(g,p["branches"],p["inverse"])
    for s in SEEDS:
        family = [trained[f"{g}_{s}"] for g in GROUPS]
        for label in ("draw","init","actor","noise","valid","params"):
            assert len({x[label] for x in family}) == 1
        expected, valid = expected_samples(s)
        assert pilot["draws"][str(s)] == dict(draw=expected, valid=valid, noise=family[0]["noise"])
        assert family[0]["draw"] == expected and family[0]["valid"] == valid
        for g,row in zip(GROUPS,family):
            assert (row["source"],row["name"],row["seed"],row["alpha"]) == (FIT,g,s,.125)
            assert row["gpu"] == keys.index((g,s)) % 3
            assert all(_sha(row[k]) for k in ("sha","draw","noise","actor","actor_after","init","after"))
            assert row["actor"] != row["actor_after"] and row["init"] != row["after"]
            assert 0 < row["learned"] <= row["params"] and row["seconds"] > 0 and row["peak_mb"] > 0
            assert [v["step"] for v in row["logs"]] == [1,600,1200]
            coeff = _terms(g)
            for v in row["logs"]:
                assert set(v["terms"]) == set(coeff) and v["grad"] > 0.
                expected_loss = sum(coeff[k]*t for k,t in v["terms"].items())
                assert _finite(v["loss"]) and isclose(expected_loss,v["loss"],rel_tol=1.e-5,abs_tol=1.e-6)
                grads = v["gradients"]
                assert all(grads[k] > 0 for k in ("actor","camera","observation","goal","action"))
                assert (grads["forward"] > 0) == ("forward" in coeff)
            _eval(g,verify[f"{g}_{s}"])
