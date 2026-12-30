"""Replay V0.5.5 supplement II on the downloaded, read-only evaluation archive.

The input to research_check is the frozen run plan (including model and
capture fingerprints).  The per-step observation tensors and actual checkpoint
bytes stay on A10.  This adapter verifies archived identities and scoring
evidence, not the current remote files or a new physics rollout.
"""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile


# Run-time locks and the independently transferred inputs.json files, preserved
# with the original job. Compressed archives can be repacked without changing
# any evidence. The score summaries below are never used to infer expected IDs.
LOCKS = {
    "logs/v055f_design.json": "9fbc32f33bbeccea135c9959a68099ac7c8ab68bd16e0aa529cd16a82109f637",
    "logs/v055f_selection.json": "56e1d43483fb0f3c11bcb4a5be8409e94b22a79ae272763990741951b0303d7f",
    "logs/v055g_fit.json": "d1515dbe8946ba2b82e89c1eb83fb3408f669c03743f9443a2fe9127c11ae6cc",
    "logs/v055g_screen.json": "3163b0097e3597ce9ab654a51ee114321831294de976988ea56281e0ad71c4aa",
    "logs/v055h_timing.json": "7d711c638e8def0b49613d4edf0f480518dbc294badfbcc860cd04268bfc8ee1",
}
MANIFESTS = {
    "pilot": "7c109ebf167c52623d1ebd66f9a435d0ba2606152bdfebf255bbcd94b6f77452",
    "main": "07f7b75d64f81aca2e19533fd86b6fac91fc0ac02102421093205a772fdc8e56",
    "timing": "67da5d5e85cae59708168f90cbd6cd48c54ba8315058009f0d0ac73b76727d53",
}
PILOT = "runs/v055f_pilot/"
TRAIN = "runs/v055g_fit/summary.json"
REPORT = "runs/v055g_report/"
DERIVED = ("rows", "clean", "summary", "stats", "timing")
TOTALS = {"pilot": 120, "main": 960, "clean": 40, "timing": 80}
METRICS = ("bridge", "native", "event", "passed")
COLORS = ("red", "yellow", "green")


def inputs(root):
    """Original inputs and optional derived summaries under the project mirror."""
    names = [*LOCKS, TRAIN, PILOT+"summary.json", PILOT+"results.json", PILOT+"stage.json"]
    names.extend(REPORT+k+".json" for k in DERIVED)
    names.extend(f"uploads/v055g_raw_{k}.tar.gz" for k in MANIFESTS)
    return [Path(root)/"results"/name for name in names]


def _require(test, message):
    if not test:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _load(data):
    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(data, object_pairs_hook=unique)


def _write(path, value):
    data = value if isinstance(value, str) else json.dumps(value, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
    return _sha(path.read_bytes())


def _frozen(path, expected):
    _require(path.is_file(), f"missing frozen input: {path.name}")
    data = path.read_bytes()
    _require(_sha(data) == expected, f"frozen input / weight identity mismatch: {path.name}")
    return _load(data)


def _archive(path, phase, jobs):
    expected = {j["run"]+".json" for j in jobs}
    if phase == "main":
        expected.add("events.json")
    _require(path.is_file(), f"missing archive: {path.name}")
    blobs = {}
    # Do not extract paths supplied by the archive.
    try:
        with tarfile.open(path, "r|gz") as archive:
            for item in archive:
                _require(item.isfile() and 0 < item.size < 1_000_000, f"invalid member: {item.name}")
                _require(item.name in expected or item.name == "inputs.json", f"extra shard: {item.name}")
                _require(item.name not in blobs, f"duplicate shard: {item.name}")
                blobs[item.name] = archive.extractfile(item).read()
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ValueError(f"archive unreadable: {path.name}") from exc
    missing = (expected | {"inputs.json"}) - blobs.keys()
    _require(not missing, f"missing shard: {sorted(missing)}")
    manifest = blobs.pop("inputs.json")
    _require(_sha(manifest) == MANIFESTS[phase], f"frozen shard manifest mismatch: {phase}")
    hashes = _load(manifest)
    _require(set(hashes) == expected, f"unplanned shard set: {phase}")
    for name, data in blobs.items():
        _require(_sha(data) == hashes[name], f"shard fingerprint mismatch: {name}")
    return {k: _load(v) for k, v in blobs.items()}


def _training(fit, records):
    """Compare matched initializations/draws, budgets and *logged* objectives."""
    terms = {
        "forward": {"Fwd", "Split", "Blind", "Clean"},
        "position relative hold lost": {"Fwd", "Split", "Clean"},
        "next far": {"Inv", "Split", "Blind", "Clean"},
    }
    for t in fit["seeds"]:
        matched = set()
        for g in fit["methods"]:
            if g == "Clean" and t != 681:
                continue
            key = f"{g}_{t}"
            model = records[key]
            _require((model["method"], model["seed"], model["variant"]) == (g, t, fit["variant"]),
                     f"checkpoint version: {key}")
            _require(model["plan"] == LOCKS["logs/v055g_fit.json"], f"training plan: {key}")
            if g != "Clean":
                matched.add((model["init"], model["draw"]))
            log = model["log"]
            _require([e["step"] for e in log] == [1, *range(100, fit["steps"]+1, 100)],
                     f"training steps: {key}")
            fields = {"loss", "step", "action", "smooth"}
            for names, enabled in terms.items():
                if g in enabled:
                    fields.update(names.split())
            _require(all(set(e) == fields and all(map(math.isfinite, e.values())) for e in log),
                     f"loss ablation: {key}")
        _require(len(matched) == 1, f"initialization / sample draw: {t}")
    base, extra = records["Split_681"], records["Clean_681"]
    _require(base["init"] == extra["init"] and base["draw"] != extra["draw"],
             "Clean is the one-seed sampling control")


def _design(src):
    d, choice, fit, screen, timing = [_frozen(src/k, v) for k, v in LOCKS.items()]
    pilot = _frozen(src/PILOT/"summary.json", d["pilot"])
    stage = _frozen(src/PILOT/"stage.json", "2aaa7c07284fbd6b0c6890dda612cf86694ee1b2c3276b39fa7f1798e58e6456")
    selected = _frozen(src/PILOT/"results.json", fit["selection"])
    models = _frozen(src/TRAIN, screen["summary"])
    _require(selected["selection"] == timing["selection"] == LOCKS["logs/v055f_selection.json"]
             and choice["design"] == fit["pilot"] == LOCKS["logs/v055f_design.json"]
             and fit["stage"] == stage["sha"] and screen["train"] == LOCKS["logs/v055g_fit.json"]
             and fit["variant"] == selected["variant"] == "Blend", "unlinked plans")
    _training(fit, models)
    pilots = [j for rank in d["ranks"] for j in rank[:3]]
    fixes = [j for rank in d["ranks"] for j in rank[3:5]]
    train = [s for j in fixes if j["panel"].startswith("train") for s in j["seeds"]]
    dev = next(j["seeds"] for j in fixes if j["panel"] == "dev")
    panels = choice["planned"]
    roots = sum(panels, [])
    _require(panels == timing["layouts"] == [rank[-1]["seeds"] for rank in d["ranks"]]
             and (len(train), len(dev), len(roots)) == (70, 10, 40)
             and len(set(train+dev+roots)) == 120, "simulator root split overlap")
    _require(len({(p["draws"], p["init"]) for p in pilot.values()}) == 1, "pilot initialization")
    anchors = {}
    for j in pilots + screen["jobs"]:
        name = j["run"]
        _require(j["task"] == "sort_blocks" and j["packets"] == 118 and j["extend"]
                 and not j["recovery"], f"control budget: {name}")
        key = j["key"]
        if j["panel"] == "dev":
            _require(j["seeds"] == dev and pilot[key]["protocol"] == d["base"]
                     and pilot[key]["sha"] == j["weights"], f"pilot checkpoint: {name}")
        else:
            _require(j["seeds"] == panels[int(j["panel"][-1])] and j["variant"] == fit["variant"]
                     and key == f'{j["policy"]}_{j["training"]}' and j["weights"] == models[key]["sha"],
                     f"screen checkpoint: {name}")
        state = tuple(j[k] for k in ("anchor", "state_sha", "fork_sha", "tx_sha"))
        _require(anchors.setdefault(j["panel"], state) == state, f"unpaired start: {name}")
    extra = [dict(j, run=f'v055h_{mode}_{j["panel"]}', policy=mode)
             for j in screen["jobs"] if j["key"] == "Split_681" for mode in timing["mode"]]
    return dict(pilot=pilots, main=screen["jobs"], timing=extra), roots, selected, models, fit, choice

def _check_episode(row, name):
    """Recompute each bridge from lift intervals, never classify a miss as invalid."""
    _require(all(type(row[k]) is bool for k in (*METRICS, "strict", "home")), f"score type: {name}")
    _require(row["total"] == 114*5*14 and len(row["edit_axes"]) == 14
             and sum(row["edit_axes"]) == row["edits"] and row["task_edits"] == 0,
             f"action audit: {name}")
    passed = row["home"]
    strict = bridge = True
    event = not row["same_hand_overlap"]
    for i, color in enumerate(COLORS):
        piece = row["pieces"][color]
        start = 121+140*i
        held = any(a <= start and b >= start+29 for a, b in piece["intervals"])
        ok = piece["stable"] and piece["released"]
        evidence = row["targets"][i] and piece["pickup"] and piece["transport"]
        _require(piece["bridge"] is held and piece["passed"] is ok and piece["evidence"] is evidence
                 and piece["target"] == row["targets"][i], f"block evidence: {name}/{color}")
        passed &= ok
        strict &= evidence
        event &= piece["event"]
        bridge &= held
    _require(row["passed"] == passed and row["strict"] == (passed and strict)
             and row["bridge"] == (passed and strict and bridge)
             and row["event"] == (passed and event), f"episode evidence: {name}")


def _key(r):
    return f'{r["group"]}_{r["training"]}_{r["seed"]}'


def _rows(raw, job, key):
    name = job["run"]
    rows = raw["rows"]
    _require(raw["job"] == name and len(rows) == 10 and [r["seed"] for r in rows] == job["seeds"],
             f"missing or duplicate episode: {name}")
    group = "Split" if key == "timing" else job["policy"]
    for r in rows:
        _require(r["group"] == group and r["training"] == job["training"], f"run identity: {name}")
        _check_episode(r, name)
    return [dict(r, group=job["policy"]) for r in rows]


def _metrics(rows):
    return {g: {k: sum(r[k] for r in rows if r["group"] == g) for k in METRICS}
            for g in sorted({r["group"] for r in rows})}


def _adapt(src, out, key, jobs, shards, observed):
    """Adapt immutable scoring chunks separately from the merged result stream."""
    name = {"pilot": "v055f_design", "timing": "v055h_timing"}.get(key, "v055g_screen")
    plan = f"logs/{name}.json"
    fingerprint = LOCKS[plan]
    run = f"{name}_{key}"

    def jsonl(rows):
        return "".join(json.dumps(dict(id=_key(r), run_id=run, input_sha256=fingerprint,
                                       status="ok", score=int(r["bridge"])))+"\n" for r in rows)

    expected, checksums = [], {}
    for j in jobs:
        expected.extend(f'{j["policy"]}_{j["training"]}_{i}' for i in j["seeds"])
        item = f'raw/{j["run"]}.jsonl'
        checksums[item] = _write(out/item, jsonl(shards[j["run"]]))
    _require(len(expected) == len(set(expected)) == TOTALS[key] and
             Counter(_key(r) for r in observed) == Counter(expected), f"ID reconciliation: {key}")
    cfg = dict(run_id=run, input=os.path.relpath(src/plan, out), input_sha256=fingerprint,
               expected_ids=expected, results=key+"_results.jsonl", shards=key+"_shards.json",
               min_score=0, max_score=1)
    _write(out/cfg["results"], jsonl(observed))
    _write(out/cfg["shards"], {"shards": checksums})
    _write(out/(key+".json"), {"experiment": cfg})


def _index(rows):
    data = []
    for r in rows:
        _require(all(type(r[k]) is bool for k in METRICS), "score type")
        data.append([_key(r), *(r[k] for k in METRICS)])
    return sorted(data)


def _derived(src, name, expected, compare, repairs):
    """Only repair the primary score projection, never infer missing physics."""
    path = src/REPORT/(name+".json")
    actual = path.read_bytes() if path.is_file() else None
    try:
        record = _load(actual) if actual is not None else None
        if record is not None and compare(record) == compare(expected):
            return record
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        pass
    repairs.append(dict(summary=name+".json", source_sha256=_sha(actual) if actual is not None else None,
                        reason="absent" if actual is None else "corrupt or inconsistent",
                        action="recompute score fields from verified shards in new output"))
    return expected


def replay(root, out):
    """Create new evidence. Requires a fresh output, no source files are updated."""
    import pairs65
    import stats68

    src = (Path(root)/"results").resolve()
    out = Path(out).resolve()
    _require(not out.is_relative_to(src), "evidence directory overlaps the input mirror")
    _require(all(p.resolve().is_relative_to(src) for p in inputs(root)), "input outside mirror")
    jobs, roots, selected, models, fit, choice = _design(src)
    # Accept LF and CRLF checkouts of the same frozen Python modules.
    for mod, digest in [(stats68, fit["source"]["stats68.py"]),
                        (pairs65, "250e029f8a66143715b6c1754246efb136ea8c25c78e94e358f815fa79ea3584")]:
        _require(_sha(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n")) == digest,
                 f"scoring implementation changed: {mod.__name__}")
    _require(fit["contrasts"] == [list(c) for c in stats68.CONTRASTS], "comparison family")
    shards, cases = {}, {k: [] for k in TOTALS}
    for phase, planned in jobs.items():
        raw = _archive(src/f"uploads/v055g_raw_{phase}.tar.gz", phase, planned)
        if phase == "main":
            events = raw["events.json"]
            _require([e["completed"] for e in events] == [*range(101), 100]
                     and events[-1]["state"] == "done"
                     and all(e["version"] == LOCKS["logs/v055g_screen.json"] for e in events),
                     "run completion record")
        for j in planned:
            key = "clean" if j["policy"] == "Clean" else phase
            cases[key].append(j)
            shards[j["run"]] = _rows(raw[j["run"]+".json"], j, key)
    sets = {k: [r for j in batch for r in shards[j["run"]]] for k, batch in cases.items()}
    pilot = _metrics(sets["pilot"])
    _require(all(selected["groups"][g][k] == value for g, scores in pilot.items()
                 for k, value in scores.items()), "pilot counts")
    near = {r["group"] for r in sets["pilot"] if r["near"]}
    options = [g for g in choice["prefer"] if g not in near] or choice["prefer"]
    threshold = max(pilot[g]["bridge"] for g in options)-choice["tolerance"]
    _require(next(g for g in options if pilot[g]["bridge"] >= threshold) == fit["variant"],
             "pilot selection differs from preregistered rule")
    clock = [dict(r, group="Clock") for r in sets["main"] if r["group"] == "Split" and r["training"] == 681]
    timing = sets["timing"] + clock
    all_models = sets["main"] + sets["clean"]
    stats = stats68.analyze68(sets["main"], roots)
    repairs = []
    observed = {"pilot": sets["pilot"]}
    for key, name in (("main", "rows"), ("clean", "clean")):
        observed[key] = _derived(src, name, sets[key], _index, repairs)
    saved = _derived(src, "timing", dict(rows=timing),
                     lambda d: _index(dict(r, training=681) for r in d["rows"]), repairs)
    observed["timing"] = [dict(r, training=681) for r in saved["rows"] if r["group"] != "Clock"]
    summary = dict(plan=LOCKS["logs/v055g_screen.json"], group=_metrics(all_models))
    _derived(src, "summary", summary, lambda d: (d["plan"], {
        g: {k: r[k] for k in METRICS} for g, r in d["group"].items()}), repairs)
    _derived(src, "stats", stats, lambda value: value, repairs)
    # For replay, training and weights remain frozen. Errors above do not
    # schedule GPU jobs or touch either raw data or any published summary.
    out.mkdir(parents=True, exist_ok=True)
    _require(not any(out.iterdir()), "fresh output directory required")
    (out/"raw").mkdir()
    for key, batch in cases.items():
        _adapt(src, out, key, batch, shards, observed[key])
    for name, content in (("events", events), ("stats", stats), ("rows", sets["main"]),
                          ("clean_rows", sets["clean"]), ("timing_rows", timing), ("summary", summary),
                          ("pilot_rows", sets["pilot"])):
        _write(out/(name+".json"), content)
    _require(_load((out/"stats.json").read_bytes()) ==
             stats68.analyze68(_load((out/"rows.json").read_bytes()), roots), "statistics readback")
    result = dict(episodes={k: len(v) for k, v in sets.items()}, layouts=stats["layouts"],
                  training=stats["training"], counts=stats["counts"], tests=stats["tests"],
                  interaction=stats["interaction"], pilot={g: v["bridge"] for g, v in pilot.items()},
                  timing={g: v["bridge"] for g, v in _metrics(timing).items()},
                  clean=summary["group"]["Clean"]["bridge"], repairs=repairs,
                  hashes=dict(plans=LOCKS, shard_manifests=MANIFESTS),
                  checks=dict(simulation_roots=dict(train=70, development=10, fresh=len(roots)),
                              matched_seeds=fit["seeds"], optimizer_steps=fit["steps"],
                              checkpoints=len(models), bootstrap=stats["bootstrap"],
                              policy_failures={k: sum(not r["bridge"] for r in a) for k, a in sets.items()},
                              empty_grasps=sum(p["empty"] for r in sets["main"] for p in r["pieces"].values()),
                              safety_steps=sum(r["edit_steps"] for r in sets["main"]),
                              task_edits=sum(r["task_edits"] for r in sets["main"])),
                  scope="archived sim scoring shards and frozen identities, no new physics or live weights")
    _write(out/"replay.json", result)
    return result
