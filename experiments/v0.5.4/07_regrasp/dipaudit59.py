"""Read-only CPU audit of transient co-descent, in addition to the last-state score.

python -B src/dipaudit59.py runs/v054c_dip_dev --dev
python -B src/dipaudit59.py runs/v054c_dip
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import obscheck59 as obs
from obscheck59 import read, require


def dip_steps(arm, brick, c, stop, first):
    """Recheck every prefix from first detection; the first scan in inspect()
    already ruled out all earlier time points. No post-intervention frames.
    """
    lo = 5 * (obs.ANCHORS[c] + 4 + 14)
    k = 7 * int(c != 1)
    hand = arm[lo:stop, k:k+7]
    tip = obs._tcp(hand)
    center = obs.center(brick[lo:stop])
    z0 = obs.center(brick[19:20])[0, 2]
    hits = []
    for step in range(first, stop + 1):
        n = step - lo
        status = obs.physical(tip[:n], hand[:n, 6], center[:n], z0, lo + 1)
        if status["truth"] == "dip":
            hits.append(step)
    require(hits and hits[0] == first, "inconsistent physical prefix")
    return set(hits)


def batch(entry):
    name, job = entry["name"], entry["job"]
    d = Path("runs", name)
    require(Path("logs", name + ".exit").read_text().strip() == "0", "unfinished", name)
    require(read(d / "config.json")["job"] == job and job["recover"], "job mismatch", name)
    data = obs.inspect(name)
    require(len(data) == 30, name, "missing attempts")
    checks = defaultdict(list)
    with (d / "trace.jsonl").open() as stream:
        for row in map(json.loads, stream):
            for v in row["meta"]["checks"]:
                checks[row["i"], v["c"]].append((row["q"] * 5, v["label"], v["trigger"]))
    names = read(d / "config.json")["objects"]
    if any(r["target"] and r["first_dip"] for r in data):
        with np.load(d / "state.npz") as ar:
            arm, objects = ar["arm"], ar["objects"]
    for r in data:
        i, c, stop = r["slot"], r["c"], r["step"]
        times = checks[i, c]
        require(times[-1][2] or times[-1][0] == 5 * (obs.ANCHORS[c] + 4 + 32), name, "cutoff")
        if not r["target"]:
            continue
        require(times[-1] == (stop, r["label"], r["trigger"]), name, "trigger mismatch")
        hits = set()
        if r["first_dip"] is not None:
            b = objects[:, i, names.index(r["color"] + "_brick")]
            hits = dip_steps(arm[:, i], b, c, stop, r["first_dip"])
        ticks = {t for t, _, _ in times}
        alarms = {t for t, label, _ in times if label == "dip"}
        r.update(report=bool(alarms), first_alarm=min(alarms, default=None),
                 dip_steps=len(hits), last_dip=max(hits, default=None),
                 dip_events=sum(t - 1 not in hits for t in hits),
                 checkable=bool(ticks & hits), simultaneous=bool(alarms & hits),
                 first_match=min(alarms & hits, default=None))
    return data


def totals(rows):
    use = [r for r in rows if r["target"]]
    dips = [r for r in use if r["first_dip"] is not None]
    triggered = [r for r in dips if r["trigger"]]
    reported = [r for r in use if r["report"]]
    alarms = [r for r in dips if r["report"]]
    def count(items, key):
        return sum(bool(r[key]) for r in items)
    statuses = {k: Counter(r["label"] for r in use if r["truth"] == k) for k in obs.CLASSES}
    return dict(n=len(rows), targets=len(use), no_target=len(rows)-len(use),
                layouts=len({r["seed"] for r in rows}), truth=len(dips), reports=len(reported),
                confirmed=len(alarms), events=sum(r["dip_events"] for r in dips),
                checkable=count(dips, "checkable"), simultaneous=count(dips, "simultaneous"),
                early=sum(r["first_alarm"] < r["first_dip"] for r in alarms),
                late=sum(r["first_alarm"] > r["last_dip"] for r in alarms),
                missed=len(dips)-len(alarms), false_reports=len(reported)-len(alarms),
                triggered=len(triggered), false_trigger_after_dip=count(triggered, "false_trigger"),
                needed_trigger_after_dip=count(triggered, "need"),
                unclear_trigger_after_dip=count(triggered, "unknown_trigger"),
                false_trigger_after_alarm=count(reported, "false_trigger"),
                all_triggers=count(use, "trigger"), false_triggers=count(use, "false_trigger"),
                missed_triggers=count(use, "missed_trigger"), confusion=statuses,
                end_after_dip=Counter(r["truth"] for r in dips))


def panel(tag):
    entries = read(Path("logs", f"v054c_{tag}.json"))["study"]
    main = tag == "main"
    if main:
        plan = read(Path("logs/v054c_plan.json"))
        expected = {(s, sd, i) for s, sd in plan["methods"] for i in plan["fresh"]}
        observed = [(j["source"], j["sd"], i) for j in (e["job"] for e in entries) for i in j["seeds"]]
        require(len(observed) == len(expected) == 520 and set(observed) == expected, "main layout coverage")
    else:
        entries = [e for e in entries if e["job"].get("fault")]
    require(len(entries) == (52 if main else 1), tag, "batch count")
    rows = []
    for e in entries:
        j = e["job"]
        require(bool(j.get("fault")) != main and j["split"] == ("fresh" if main else tag), tag, e["name"])
        rows.extend(batch(e))
    result = totals(rows)
    key = "source" if main else "injection"
    result["by_" + key] = {k: totals([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
    return result, rows


def main(out, dev):
    require(not out.exists(), "provide a new output directory", out)
    result = dict(protocol=dict(
        cutoff="First trigger or u32 inclusive. The check at q sees only physical steps 1 through 5*q.",
        truth="Attempts with any confirmed physical dip per obscheck59, excluding absent targets.",
        reports="Attempts with a dip output anywhere in the same initial trajectory.",
        confirmed="Both occur in the attempt, possibly at different times.",
        checkable="A physical dip includes at least one five-step observation time.",
        simultaneous="A dip label and physical dip coincide at the same observation time.",
        triggered="Retry after any physical dip. False only when held or dipping at intervention.",
        confusion="Rows: physical status at cutoff. Columns: logged label. Missing cells are zero.",
        inference="Descriptive counts. Repeated layouts and model seeds are not independent trials."))
    records = []
    for tag in (("pilot", "revision") if dev else ("pilot", "revision", "main")):
        result[tag], rows = panel(tag)
        for r in rows:
            records.append(dict(panel=tag, **r))
        print(tag, {k: v for k, v in result[tag].items() if type(v) is int}, flush=True)
    text = json.dumps(result, allow_nan=False, indent=2)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "attempts.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    main(args.out, args.dev)
