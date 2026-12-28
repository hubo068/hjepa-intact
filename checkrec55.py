"""Post-experiment diagnostic. Run python -B src/checkrec55.py in the project.

Two distinct comparisons:
  1. Replay four recovery decisions on exactly the same first-attempt sensors.
     Outcomes of actions that were never executed cannot be inferred.
  2. Compare first attempts actually executed in matched Joint/Obs/Fixed runs.
     No packet at or after the recovery decision enters the trajectory metrics.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import recovery55 as R


ROOT = Path(".")
PLAN = Path("logs/v53b_plan.json")
OUT = Path("runs/v53b_report")
HEADS = ("Joint", "Obs", "Fixed", "MeanHidden")
REFERENCES = ("Obs", "Fixed")
MAPPING = dict(held="accept", miss="relocate", descent="lift", slip="search")


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def replay(job, record, models):
    """Restrict the input to probabilities, past observations and saved h."""
    att = record["attempts"][0]
    seq, h, p = att["frames"], record["hidden"], att["prob"]
    sd, source = job["sd"], job["label"]
    require(att["start"] == 4 and att["end"] == 4 + job["A"] + 26 and
            len(seq) == att["end"] - att["start"] + 1, "First-attempt boundary mismatch")
    require(max(p, key=p.get) == att["pred"], "Logged verifier decision differs")
    joint = models["Joint", sd]
    scores = {"Joint": R.predict(joint, p, seq, h),
              "Obs": R.predict(models["Obs", sd], p, seq),
              "MeanHidden": R.predict(joint, p, seq, joint["center"])}
    decisions = {k: max(s, key=s.get) for k, s in scores.items()}
    decisions["Fixed"] = "accept" if att["pred"] == "held" else "relocate"
    live = source if source in REFERENCES else "Joint"
    require(decisions[live] == record["action"], "Online/replay decision differs")
    if live == "Fixed":
        require(record["policy"] is None, "Unexpected policy on Fixed branch")
    else:
        np.testing.assert_allclose([scores[live][k] for k in R.ACTIONS],
                                   [record["policy"][k] for k in R.ACTIONS],
                                   rtol=0., atol=1e-8)
    row = dict(seed=record["seed"], A=job["A"], sd=sd, source=source,
               run=job["name"], slot=record["i"], case=record["case"],
               color=record["color"], truth=att["truth"], strict=bool(att["ok"]),
               verifier=att["pred"], expert=MAPPING[att["truth"]],
               executed=record["action"], **decisions)
    for name in HEADS[1:]:
        row["change_" + name] = decisions["Joint"] != decisions[name]
        if name in scores:
            row["tv_" + name] = sum(abs(scores["Joint"][k] - scores[name][k])
                                     for k in R.ACTIONS) / 2.
    return row


def replay_summary(rows):
    """Expert agreement is a diagnostic of action choice, not recovery success."""
    result = dict(n=len(rows), layouts=len({r["seed"] for r in rows}),
                  truth={k: sum(r["truth"] == k for r in rows) for k in R.CLASSES})
    for name in HEADS:
        matched = sum(r[name] == r["expert"] for r in rows)
        scores = dict(correct=matched, agreement=matched / len(rows),
                      false_accept_strict=sum(r[name] == "accept" and not r["strict"] for r in rows),
                      extra_recovery_strict=sum(r[name] != "accept" and r["strict"] for r in rows),
                      choices={a: sum(r[name] == a for r in rows) for a in R.ACTIONS})
        if name != "Joint":
            changed = [r for r in rows if r["change_" + name]]
            scores.update(changed=len(changed), changed_layouts=len({r["seed"] for r in changed}),
                          joint_only_correct=sum(r["Joint"] == r["expert"] for r in changed),
                          alternative_only_correct=sum(r[name] == r["expert"] for r in changed),
                          changes_by_truth={k: sum(r["truth"] == k for r in changed) for k in R.CLASSES})
            if name != "Fixed":
                scores["mean_tv"] = float(np.mean([r["tv_" + name] for r in rows]))
        result[name] = scores
    return result


def paths(folder, job, records):
    """Read exactly the sent first-attempt packets, including transfer."""
    end = 4 + job["A"] + 26
    n = len(records)
    commands = np.full((end, n, 5, 14), np.nan)
    with (folder / "trace.jsonl").open(encoding="utf8") as f:
        for _ in range(end * n):
            packet = json.loads(next(f))
            q, i = packet["q"], packet["i"]
            require(0 <= q < end and 0 <= i < n and np.isnan(commands[q, i]).all(),
                    "Duplicate or invalid first-attempt packets")
            commands[q, i] = packet["sent"]
    measured, centers = (np.load(folder / filename, allow_pickle=False)[20:5*end]
                         for filename in ("measured.npy", "centers.npy"))
    ticks = (end - 4) * 5
    require(measured.shape == (ticks, n, 14) and centers.shape == (ticks, n, 3, 3),
            "Missing measured first-attempt steps")
    for arr in (commands, measured, centers):
        require(np.isfinite(arr).all(), "Nonfinite trajectory")
    for r in records:
        a = r["attempts"][0]
        i = r["i"]
        yield dict(cmd=commands[4:, i].reshape(ticks, 14), obs=measured[:, i].astype(float),
                   target=centers[:, i, r["color"]].astype(float),
                   frames=np.asarray(a["frames"]), hidden=np.asarray(r["hidden"]),
                   probs=np.array([a["prob"][k] for k in R.CLASSES]))


def tcp(x):
    # Right gripper pad center from the observed / commanded right wrist.
    pitch, yaw = x[:, 11], x[:, 12]
    direction = np.column_stack([np.cos(yaw) * np.cos(pitch),
                                 np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    return x[:, 7:10] + .154 * direction


def maximum_mm(delta):
    return float(np.linalg.norm(delta, axis=1).max() * 1000.)


def paired(a, b, va, vb):
    """Actual first attempts, not the counterfactual replay scores."""
    require(all(a[k] == b[k] for k in ("seed", "A", "sd", "color", "case", "slot")),
            "Unpaired episode")
    name = b["source"]
    out = dict(truth_same=a["truth"] == b["truth"], strict_same=a["strict"] == b["strict"],
               action_same=a["executed"] == b["executed"],
               verifier_same=a["verifier"] == b["verifier"],
               replay_same=a["Joint"] == a[name], other_truth=b["truth"],
               other_action=b["executed"], other_strict=b["strict"])
    for field in ("cmd", "obs", "target", "frames", "hidden", "probs"):
        out[field + "_exact"] = bool(np.array_equal(va[field], vb[field]))
    for field in ("cmd", "obs"):
        x, y = va[field], vb[field]
        delta = x - y
        angles = delta[:, 10:13]
        out[field + "_within_1e-6"] = bool(np.abs(delta).max() <= 1e-6)
        out[field + "_tcp_mm"] = maximum_mm(tcp(x) - tcp(y))
        out[field + "_jaw"] = float(np.abs(delta[:, 13]).max())
        out[field + "_angle_rad"] = float(np.abs(np.arctan2(np.sin(angles), np.cos(angles))).max())
    td = va["target"] - vb["target"]
    out.update(target_mm=maximum_mm(td), target_end_mm=maximum_mm(td[-1:]),
               hidden_rmse=float(np.sqrt(np.mean((va["hidden"] - vb["hidden"])**2))),
               verifier_tv=float(np.abs(va["probs"] - vb["probs"]).sum() / 2))
    return out


def physical_summary(items):
    result = dict(n=len(items))
    for k, value in items[0].items():
        if isinstance(value, bool) and not k.startswith("other_"):
            n = sum(item[k] for item in items)
            result[k] = dict(n=n, rate=n / len(items))
        if isinstance(value, float):
            values = [item[k] for item in items]
            result[k] = dict(zip(("p50", "p95", "max"), map(float, np.percentile(values, [50, 95, 100]))))
    result["different_actual_only"] = sum(not a["action_same"] and a["replay_same"] for a in items)
    result["different_replay_only"] = sum(a["action_same"] and not a["replay_same"] for a in items)
    result["different_both"] = sum(not a["action_same"] and not a["replay_same"] for a in items)
    return result


def main(root=ROOT):
    root = Path(root)
    plan = load(root / PLAN)
    jobs = [j for j in plan["jobs"] if j["split"] == "test"]
    names = {"Joint", "Obs", "Fixed", "BC", "Mean", "Head"}
    ids = plan["split"]["test"]
    seeds = plan["seeds"]
    require(set(seeds) == {601, 602, 603} and len(set(ids)) == 20 and
            not set(ids).intersection(plan["split"]["train"] + plan["split"]["val"]),
            "Unexpected test partition")
    models, hashes = {}, {}
    for sd in seeds:
        for g in ("Obs", "Joint"):
            path = root / f"weights/v53b/{g}_{sd}.json"
            model = load(path)
            require(model["group"] == g and model["seed"] == sd, "Wrong model assignment")
            models[g, sd], hashes[path.name] = model, digest(path)
    cells, trajectory, inputs, configs = {}, {}, {}, {}
    for j in jobs:
        g, sd = j["label"], j["sd"]
        f = root / "runs" / j["name"]
        cfg = load(f / "config.json")
        require(all(cfg[k] == v for k, v in j.items()), "Run configuration differs from plan")
        expected = None if g == "Fixed" else hashes[f"{'Obs' if g == 'Obs' else 'Joint'}_{sd}.json"]
        require(expected == cfg["recovery"], "Recovery weight hash mismatch")
        records = load(f / "results.json")
        require(len(records) == len(j["seeds"]) == 10, "Incomplete test batch")
        if g in ("Joint", *REFERENCES):
            paths_by_slot = list(paths(f, j, records))
        for i, r in enumerate(records):
            require(r["i"] == i and r["seed"] == j["seeds"][i] and r["color"] == j["colors"][i]
                    and r["case"] == j["cases"][i], "Invalid slot data")
            coord = r["seed"], j["A"], sd
            key = g, coord
            require(key not in cells, "Repeated physical cell")
            cells[key] = replay(j, r, models)
            proposal = (i, r["color"], r["case"], j["bias"][i], j["deltas"][i])
            require(inputs.setdefault(r["seed"], proposal) == proposal, "Layout mismatch")
            if g in ("Joint", *REFERENCES):
                trajectory[key] = paths_by_slot[i]
                identity = cfg["weights"], cfg["verifier"]
                require(configs.setdefault(coord, identity) == identity, "Unequal motion weights/verifier")
    coords = [(s, a, sd) for s in ids for a in (7, 10) for sd in seeds]
    require(set(cells) == {(g, c) for g in names for c in coords}, "Test grid is incomplete")
    rows = [cells[g, coord] for coord in coords for g in sorted(names)]
    joint = [cells["Joint", coord] for coord in coords]
    physical = {}
    for name in REFERENCES:
        pairs = []
        for coord in coords:
            key, k2 = ("Joint", coord), (name, coord)
            pair = paired(cells[key], cells[k2], trajectory[key], trajectory[k2])
            cells[key].update({name + "_" + k: v for k, v in pair.items()})
            pairs.append(pair)
        physical[name] = physical_summary(pairs)
    report = dict(
        protocol="Each source supplies its own first-attempt observations for four decision replays. "
                 "Fixed accepts verifier-held and otherwise relocates. MeanHidden substitutes the training "
                 "mean of Joint's raw actor channels. Agreement uses a physical proxy to expert mapping. "
                 "No unexecuted recovery outcomes are estimated. The 720 observations span 20 layouts.",
        physical_notes="Actual Joint versus Obs/Fixed over matching layout, speed and training seed. "
                       "From step 21 through the decision observation, excluding the first recovery command. "
                       "Per-pair maxima over time unless labeled end or rmse. Exact compares all components. "
                       "within_1e-6 means absolute error <=1e-6 in each native channel. Angles are componentwise. "
                       "Frames compare sensor features, not raw images. Counts are descriptive.",
        expert=MAPPING, models=hashes, plan=digest(root / PLAN),
        same_observation={g: replay_summary([r for r in rows if r["source"] == g]) for g in sorted(names)},
        all_sources=replay_summary(rows),
        joint_by_seed={str(sd): replay_summary([r for r in joint if r["sd"] == sd]) for sd in seeds},
        physical=physical)
    dest = root / OUT
    dest.mkdir(exist_ok=True, parents=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path = dest / "interventions.csv"
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report["csv_sha256"] = digest(path)
    with (dest / "interventions.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=1, allow_nan=False)
        f.write("\n")
    print("CHECKREC55_DONE", len(rows), "observations", len(joint), "Joint", flush=True)


if __name__ == "__main__":
    main()
