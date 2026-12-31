"""Sixth-round reporting checks. Reconstruct panels without loading any model or simulator."""
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re

from science_delivery import digest, load, save
from review114 import RUNS, BASE, FIT, DEV, ROOTS, PAIR, result
from stats114 import analyze, verify, MAIN, TESTS, DEVGROUPS, DEVTESTS, NEARTESTS, SEEDS, REFERENCE
from cross99 import _score


BASELINE = "v056_fit97"
PRIOR_GOALS = "v056_fit107"
OLD_STARTS = "v056_anchor89"
ALLOCATED = {FIT: 3600, DEV: 9900, ROOTS: 960, PAIR: 13500}


def check_design(name, c, plan, files):
    cfg = c["budget_policy"]
    assert (cfg["hours"], cfg["episodes"], cfg["max_gpus"], cfg["withheld"]) == (8, 560, 3, [3])
    assert cfg["allocation"] == ALLOCATED and sum(ALLOCATED.values()) <= 3600 * cfg["hours"]
    assert plan["budget"]["gpu_seconds"] == ALLOCATED[name]
    assert cfg["seed"] == 5611401
    assert cfg["layouts"] == random.Random(5611401).sample(range(120000000, 125000000), 20)
    assert cfg["seeds"] == list(SEEDS) and cfg["alpha"] == REFERENCE
    assert cfg["dev_groups"] == list(DEVGROUPS) and cfg["main"] == list(MAIN)
    assert cfg["dev_tests"] == list(DEVTESTS) and cfg["tests"] == list(TESTS)
    assert cfg["near_tests"] == list(NEARTESTS)
    if name != FIT:
        assert cfg == load(RUNS / "research" / FIT / "plan.json")["plan"]["campaign"]["budget_policy"]
        cards, wall, n = {DEV: (3, 3300, 24), ROOTS: (2, 480, 2), PAIR: (3, 4500, 32)}[name]
        assert c["device_schedule"] == dict(visible=list(range(cards)), withheld=[3], wall_limit=wall,
            max_device_seconds=cards*wall, indices=[list(range(i, n, cards)) for i in range(cards)])
        assert cards*wall == ALLOCATED[name]
        for script in ("launch113.sh", "probe113.py", "test_live113.py"):
            assert digest(Path(__file__).with_name(script)) == files["src/" + script]
    assert set(cfg["old"]) == {BASELINE, PRIOR_GOALS, OLD_STARTS, "v056_pair109"}
    for tag, sha in cfg["old"].items():
        key = "runs/research/" + tag + "/plan.json"
        assert digest(BASE / key) == files[key] == sha
    for k, h in files.items():
        if k.startswith("runs/research/"):
            base = BASE.parent / "v055i" if k.startswith("runs/research/v055i_screen/") else BASE
            assert digest(base / k) == h, k
        elif k.startswith("src/"):
            f = Path(__file__).with_name(Path(k).name)
            if f.is_file():
                assert digest(f) == h, k
    for script in ("protocol112.py", "stats114.py"):
        assert files["src/" + script] == digest(Path(__file__).with_name(script))
    split = "artifacts/v01/split.json"
    assert files[split] == load(RUNS / "research" / BASELINE / "plan.json")["files"][split]
    meta = result("v056_fit92", "pilot")["meta"]
    assert len(meta["train_seeds"]) == 34
    assert cfg["dev"] == result(OLD_STARTS)["roots"][:10]
    allroots = meta["train_seeds"] + meta["excluded_train_seeds"] + meta["dev_seeds"]
    allroots += cfg["dev"] + cfg["layouts"]
    assert len(set(allroots)) == len(allroots) == 110
    for prior in ("v056_pair93", "v056_pair99", "v056_pair104", "v056_pair109"):
        assert set(cfg["layouts"]).isdisjoint(result(prior)["statistics"]["seeds"])
    assert set(cfg["layouts"]).isdisjoint(result(OLD_STARTS)["roots"])
    for g, source in (("C101", BASELINE), ("G6", PRIOR_GOALS)):
        old = result(source, "fit")
        for s in SEEDS:
            key = f"{g}_{s}"
            assert files[f"weights/{source}/{key}.pt"] == old[key]["sha"]
    return cfg


def check_capture(c, plan, out, cfg):
    v = out["verify"]
    assert out["evaluate"] == v and plan["budget"]["captures"] == 20
    assert c["layouts"] == v["roots"] == cfg["layouts"] and len(v["prefix"]) == 2
    assert len(c["panels"]) == 2 and set(v["prefix"]) == {j["run"] for j in c["panels"]}
    for i, job in enumerate(c["panels"]):
        assert job["run"] == f"{ROOTS}_{i:02d}_capture" and job["packets"] == 4
        assert job["seeds"] == cfg["layouts"][10*i:10*i+10]
        parts = v["prefix"][job["run"]]
        assert set(parts) == {"fork.npz", "state.npz", "config.json", "tx62.npz"}
        assert all(re.fullmatch("[a-f0-9]{64}", h) for h in parts.values())


def check_gaps(row):
    """Post-settle command geometry is supplemental. The main test retains all 590 steps."""
    gaps = row["gaps"]
    assert set(gaps) == {"raw", "sent", "actual"}
    for g in gaps.values():
        assert type(g["at"]) is int and 21 <= g["at"] <= 590
        assert type(g["near"]) is int and 0 <= g["near"] <= 570
        assert math.isfinite(g["at_actual_min"]) and 0 <= g["min_mm"] <= g["at_actual_min"]
        assert bool(g["near"]) == (g["min_mm"] < 105.)
        if g["near"]:
            assert type(g["first"]) is int and 21 <= g["first"] <= g["at"]
            assert g["near"] <= 591-g["first"]
        else:
            assert g["first"] is None
    assert gaps["actual"]["min_mm"] == gaps["actual"]["at_actual_min"]


def check_trials(name, c, out, plan, files, cfg):
    dev = name == DEV
    groups, tests, roots = (DEVGROUPS, DEVTESTS, cfg["dev"]) if dev else (MAIN, TESTS, cfg["layouts"])
    assert c["groups"] == list(groups) and c["tests"] == list(tests) and c["training"] == list(SEEDS)
    assert c["layouts"] == roots and c["reference"] == {g: REFERENCE[g] for g in groups}
    assert c["primary"] == "event" and c["shuffle"] == (5611302 if dev else 5611402)
    v = out["verify"]
    n = 240 if dev else 320
    assert n == plan["budget"]["episodes"] == out["evaluate"]["episodes"] == len(v["records"])*10
    assert out["fit"]["updates"] == 0
    order = list(product(range(len(roots)//10), SEEDS, groups))
    random.Random(c["shuffle"]).shuffle(order)
    assert set(out["pilot"]["smoke"]) == {f"{name}_{g}_{s}_0" for g, s in product(groups, SEEDS)}
    prefixes = result(OLD_STARTS if dev else ROOTS)["prefix"]
    trained = result(FIT, "fit")
    old = result(PRIOR_GOALS, "fit")
    versions = {}
    for (panel, s, g), j, b in zip(order, c["jobs"], v["records"], strict=True):
        assert j["run"] == b["job"] == f"{name}_{g}_{s}_{panel}"
        assert (j["policy"], j["training"], j["panel"]) == (g, s, str(panel))
        assert j["seeds"] == roots[10*panel:10*panel+10] == [r["seed"] for r in b["rows"]]
        who = "G6" if g in ("G6Half", "G6Zero") else g
        tag = f"{who}_{s}"
        source = {"G6": PRIOR_GOALS, "C101": BASELINE}.get(who, FIT)
        assert j["key"] == tag and j["dir"] == trained[tag]["source"] == source
        assert j["weights"] == trained[tag]["sha"] == files[f"weights/{source}/{tag}.pt"]
        if source != FIT:
            assert j["weights"] == old[tag]["sha"]
        versions[tag] = j["weights"]
        assert j["fallback"] and not j["recovery"] and j["use"] == "one" and j["packets"] == 118
        assert b["reference_coefficient"] == REFERENCE[g] and b["locator"]["enabled"]
        assert b["selected"] == [1140, 0] and max(b["first"].values()) < 1.e-6
        assert b["source"]["vision100.json"] == b["locator"]["sha"]
        anchor = f"{OLD_STARTS if dev else ROOTS}_{panel:02d}_capture"
        assert j["anchor"] == anchor
        for k, h in prefixes[anchor].items():
            assert files["runs/" + anchor + "/" + k] == h
        for k, field in (("state.npz", "state_sha"), ("fork.npz", "fork_sha"), ("tx62.npz", "tx_sha")):
            assert j[field] == prefixes[anchor][k]
        for r in b["rows"]:
            assert (r["group"], r["training"]) == (g, s) and r["total"] == 7980 and not r["task_edits"]
            assert [o["direct"] or o["used"] for o in r["visual"]] == r["targets"]
            check_gaps(r)
    assert versions == out["fit"]["weights"]
    args = roots, groups, SEEDS, tests
    assert analyze(v["records"], *args) == v["statistics"]
    independent = verify(v["records"], v["statistics"], *args)
    return independent, [f"{g}_{s}_{root}" for g, s, root in product(groups, SEEDS, roots)]


def shards(d, name, metric, records, expected, p, version, items):
    """Count zero-score trials as successful execution of the evaluation protocol."""
    folder = d / (name + "_" + metric)
    folder.mkdir()
    manifests, combined = {}, []
    for b in records:
        lines = []
        for r in b["rows"]:
            score = _score(r)[0] if metric == "scores" else int(r["min_mm"] < 105.)
            lines.append(json.dumps(dict(id=f'{r["group"]}_{r["training"]}_{r["seed"]}',
                         run_id=name, input_sha256=version, status="ok", score=score)) + "\n")
        target = folder / (b["job"] + ".jsonl")
        target.write_text("".join(lines), encoding="utf8", newline="\n")
        manifests[target.name] = digest(target)
        combined.extend(lines)
    path = folder / "combined.jsonl"
    path.write_text("".join(combined), encoding="utf8", newline="\n")
    manifest = folder / "shards.json"
    save(manifest, dict(shards=manifests))
    pathcfg = folder / "input.json"
    save(pathcfg, dict(experiment=dict(run_id=name, input=os.path.relpath(p, folder),
          input_sha256=version, results=path.name, shards=manifest.name,
          min_score=0, max_score=1, expected_ids=expected)))
    items.append((name + "_" + metric, "research", pathcfg))


def audit(d, name, c, out, p, version, items):
    if not __debug__:
        raise ValueError("Assertions are required")
    frozen = load(p)
    plan, files = frozen["plan"], frozen["files"]
    cfg = check_design(name, c, plan, files)
    if name == FIT:
        from fitcheck112 import audit_fit
        audit_fit(out, c, plan, files)
    elif name == ROOTS:
        check_capture(c, plan, out, cfg)
    else:
        assert name in (DEV, PAIR)
        independent, expected = check_trials(name, c, out, plan, files, cfg)
        save(d / (name + "_physical.json"), independent)
        for metric in ("scores", "near"):
            shards(d, name, metric, out["verify"]["records"], expected, p, version, items)
