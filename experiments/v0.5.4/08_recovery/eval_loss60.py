"""CPU-only paired replay on the old v054c archive. No new layouts or files.

python -B src/eval_loss60.py [--split train|validation|both]
The archived history stops at the original alarm or u32. Frame metrics
use every observed prefix (including after an earlier shadow alarm).
First-alarm metrics instead stop at each method's first eligible decision.
Neither estimates the outcome of a new recovery trajectory.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import obscheck59 as ref
from gripplus59 import GripPlus59
from loss60 import EMPTY_JAW, Loss60
from obscheck59 import read, require


def plan(split):
    p = read(Path("logs/v054c_plan.json"))
    entries = read(Path("logs/v054c_main.json"))["study"]
    layouts = p["fresh"]
    require(len(set(layouts)) == len(layouts) == 40 and len(entries) == 52, "plan")
    want = set(layouts[:30] if split == "train" else layouts[30:])
    selected, covered = [], []
    for entry in entries:
        j = entry["job"]
        if not want.intersection(j["seeds"]):
            continue
        require(set(j["seeds"]) <= want and len(j["seeds"]) == 10 and
                entry["name"].startswith("v054c_g") and j["plus"] and j["recover"]
                and not j["fault"] and j["split"] == "fresh", entry["name"])
        covered.extend((s, j["source"], j["sd"]) for s in j["seeds"])
        selected.append(entry)
    expected = {(s, source, sd) for s in want for source, sd in p["methods"]}
    require(len(covered) == len(want)*13 and set(covered) == expected, "coverage")
    return selected


def replay(checks, c):
    old, new = GripPlus59(int(c != 1), c), Loss60(int(c != 1), c)
    for u, check in enumerate(checks):
        e = check["evidence"]
        args = (u, e["height_mm"], e["jaw"], e["front_score"],
                e["gap_mm"] if e["gap_mm"] is not None else 150.,
                e["nearest_mm"], e["offset_y_mm"], e["pad"], e["edge"], e["wrist_valid"])
        a, b = old._update(*args), new._update(*args)
        require(all(check[key] == val for key, val in a.items()), "old replay mismatch", c, u)
        yield a, b


def batch(entry):
    name, job = entry["name"], entry["job"]
    d = Path("runs", name)
    cfg = read(d/"config.json")
    require(cfg["job"] == job and abs(cfg["dt"]-1/30) < 1e-7 and
            Path("logs", name+".exit").read_text().strip() == "0", name, "batch")
    with np.load(d/"state.npz", allow_pickle=False) as data:
        arm, objects = data["arm"], data["objects"]
        require(not data["done"].any() and arm.shape == (5*job["packets"], 10, 14)
                and np.isfinite(arm).all() and np.isfinite(objects).all(), name, "state")
    traces = [[] for _ in range(10)]
    with (d/"trace.jsonl").open() as stream:
        for r in map(json.loads, stream):
            tr = traces[r["i"]]
            require(len(tr) == r["q"], "clock", name, r["i"])
            tr.append(r)
    for i, tr in enumerate(traces):
        require(len(tr) == job["packets"], "length", name, i)
        for c, color in enumerate(ref.COLORS):
            target, _, _ = ref.select(tr, c, True)
            checks = [v for r in tr for v in r["meta"]["checks"] if v["c"] == c]
            outputs = list(replay(checks, c))
            if not target:
                yield None
                continue
            anchor = ref.ANCHORS[c]
            brick = objects[:, i, cfg["objects"].index(color+"_brick")]
            timeline = []
            for u in range(18, len(checks)):
                q = anchor + 4 + u
                step = 5*q
                np.testing.assert_allclose(tr[q]["obs"], arm[step-1, i], atol=1e-5, rtol=0)
                physical = ref.reference(arm[:step, i], brick[:step], c, q, anchor)
                e = checks[u]["evidence"]
                require(abs(physical["jaw"] - e["jaw"]) < 1e-4, "jaw clock", name, i, q)
                timeline.append((u, physical, outputs[u]))
            yield (job["seeds"][i], c, timeline)


def summarize(rows, model):
    ticks, triggers, dips = Counter(), Counter(), Counter()
    correct, missed = Counter(), Counter()
    alarm_times = Counter()
    slip_lags = []
    for _, c, seq in rows:
        last = seq[-1][1]
        alarm = None
        simultaneous = reported = False
        for u, m, pair in seq:
            output = pair[model]
            truth = m["truth"]
            if u >= 20:
                # Frame-by-frame agreement, including shadow decisions that
                # would not be observed after executing a new intervention.
                yes = output["recover"]
                ticks["n"] += 1
                ticks[truth] += 1
                ticks[truth+"_alerts"] += int(yes)
                if yes and alarm is None:
                    alarm = (u, m, output)
            if alarm is None or alarm[0] == u:
                reported |= output["label"] == "dip"
                simultaneous |= truth == "dip" and output["label"] == "dip"
        cutoff = alarm[1] if alarm else last
        dip = cutoff["first_dip"] is not None
        dips["physical"] += int(dip)
        dips["reported"] += int(reported)
        dips["simultaneous"] += int(simultaneous)
        dips["false_report"] += int(reported and not dip)
        dips["alarm_after_dip"] += int(dip and alarm is not None)
        if not alarm:
            if last["truth"] in ref.LOST:
                missed[last["truth"]] += 1
            continue
        u, m, output = alarm
        truth = m["truth"]
        triggers[truth] += 1
        correct[truth] += int(output["label"] == truth)
        alarm_times[u] += 1
        if truth == "slip":
            slip_lags.append(5*(u+4+ref.ANCHORS[c]) - m["first_slip"])
            triggers["slip_closed_at_alarm"] += int(m["jaw"] < 3.2)
    metrics = dict(alarms=sum(alarm_times.values()), alarm_truth=triggers, named_correct=correct,
                   missed={k:missed[k] for k in ref.LOST}, false_alarm=triggers["held"]+triggers["dip"],
                   unknown_alarm=triggers["unknown"], ticks=ticks, dips=dips,
                   median_slip_lag_steps=median(slip_lags) if slip_lags else None,
                   alarm_u=alarm_times)
    return metrics


def evaluate(split):
    entries = plan(split)
    rows = [r for entry in entries for r in batch(entry) if r is not None]
    exposure = Counter(r[-1][1]["truth"] for _, _, r in rows)
    slips = [(seed, r[-1][1]) for seed, _, r in rows if r[-1][1]["truth"] == "slip"]
    result = dict(layouts=len(set(s for s, _, _ in rows)), episodes=len(entries)*10,
                  attempts=len(entries)*30, targets=len(rows), skipped=len(entries)*30-len(rows),
                  old_cutoff=exposure, slip_layouts=len({s for s, _ in slips}),
                  slip_closed_at_cutoff=sum(m["jaw"] < 3.2 for _, m in slips),
                  old=summarize(rows, 0), new=summarize(rows, 1))
    if split == "train":
        # Fit using only terminal sensor measurements in physical empty
        # grasps. Do not refit or adapt to any validation histories.
        ref_jaw = {ref.COLORS[c]: round(median(r[-1][2][0]["evidence"]["jaw"]
                   for _, k, r in rows if k == c and r[-1][1]["truth"] == "empty"), 5)
                   for c in (1, 2)}
        require(tuple(ref_jaw.values()) == EMPTY_JAW[1:], "train-only median mismatch", ref_jaw)
        result["empty_reference"] = ref_jaw
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation", "both"), default="both")
    args = parser.parse_args()
    parts = ("train", "validation") if args.split == "both" else [args.split]
    print(json.dumps({s:evaluate(s) for s in parts}, indent=2, allow_nan=False))
