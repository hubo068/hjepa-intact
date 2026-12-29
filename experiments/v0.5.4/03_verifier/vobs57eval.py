"""Freeze the pre-specified comparison, then unseal the held-out replay.

The only observation input is verifier55 frame history. The recovery ranking
is already committed by the previous experiment before each branch began.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import betaincinv

import vobs57 as V
from vobs57fit import sha, table, write, verify_panel, check_old, PLAN

LOCK = Path("logs/v054_vobs_freeze.json")
TEST = Path("cache/v53d/test.jsonl")
METHODS = (*V.NAMES, "Review")
MOVES = ("lift", "relocate", "search")
LEVELS = ("all", "locked", "top90")
CONTROLS = ("Old", "Single")
BOOT = 570310


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def check_hashes(manifest):
    for p, h in manifest.items():
        if sha(Path(p)) != h:
            raise ValueError("Changed dependency: " + p)


def freeze():
    manifest = V.load(V.OUT / "development_manifest.json")
    check_hashes(manifest)
    manifest.update({str(p): sha(p) for p in (Path("src/vobs57eval.py"),
                                              V.OUT / "development_manifest.json")})
    # Localized review changes the decision only for directly measured low
    # hand heights. It never reads the simulator intervention condition.
    cal = V.load(V.ROOT / "calibration.json")
    rows = list(csv.DictReader((V.OUT / "validation.csv").open()))
    use = [r for r in rows if r["group"] == ("Vobs" if float(r["hand_mm"]) <= V.LOW_MM else "Old")]
    assert len(use) == len({(r["seed"], r["A"]) for r in use}) == 40
    cal["Review"] = dict(cut=sorted(float(r["confidence"]) for r in use)[4])
    protocol = dict(frozen=now(), methods=METHODS, hashes=manifest, calibration=cal, test=str(TEST),
                    scope="V53d, 120 layouts x 2 speeds. Only first-attempt final decisions.",
                    primary="Vobs minus Old and Single, false release per failed attempt at matched 90% coverage. Exact layout flip tests, two contrasts Holm-corrected.",
                    screening="Full coverage, validation cutoff at 90%, and exact top 90% by confidence on each panel. Tie break by archive order. All successes and failures retained as denominators. A rejection delegates to Old for downstream scoring.",
                    gate="Old and Refit use argmax; four neural ablations use strict sigmoid >=0.5. Review routes hand <=35 mm to Vobs, others to Old.",
                    consequence="Reuse recorded ungated INTACT_601 recovery utility maximizer whenever intervention is requested, with same-state outcomes. Also fixed relocation. No live control or alternative branch synthesis.",
                    bootstrap=dict(draws=20000, seed=BOOT))
    write(LOCK, protocol)
    print("FROZEN", sha(LOCK), protocol["frozen"], flush=True)


def decision(net, frames, name, calibration):
    if name == "Review":
        name = "Vobs" if frames[-1][0] <= V.LOW_MM else "Old"
    return V.predict(net, frames, name, calibration[name])


def recorded(r):
    v, = [v for v in r["votes"]["INTACT"] if v["sd"] == 601]
    utility = {}
    for k in MOVES:
        pred = v["pred"][k]
        utility[k] = pred["p"] - .05 * (50 if k == "lift" else (40 + r["A"]) * 5) / 250 - .02 * pred["mm"] / 1000
        assert abs(utility[k] - pred["utility"]) < 1e-6
    pick = max(MOVES, key=utility.get)
    assert ("accept" if r["first"]["pred"] == "held" else pick) == v["action"]
    return pick


def count(rows, key):
    return sum(int(r[key]) for r in rows)


def rate(num, den):
    return num / den if den else None


def classification(rows):
    matrix = np.zeros((4, 4), int)
    for r in rows:
        matrix[V.CLASSES.index(r["truth"]), V.CLASSES.index(r["state"])] += 1
    n = len(rows)
    p = np.array([r["p"] for r in rows])
    y = np.array([r["ok"] for r in rows], float)
    bins = np.minimum((p * 5).astype(int), 4)
    ece = sum(abs((p[bins == b] - y[bins == b]).sum()) for b in range(5)) / n
    f1 = 2 * np.diag(matrix) / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    return dict(n=n, confusion=matrix.tolist(), correct=int(np.trace(matrix)),
                macro_f1=float(f1.mean()), brier=float(((p - y)**2).mean()), ece5=float(ece))


def outcomes(r, d, known, choice):
    f = r["first"]
    done = f["ok"]
    held = d["hold"]
    legacy = f["pred"] == "held"
    effective = held if known else legacy
    branches = r["branches"]
    pick = "accept" if effective else choice
    b = dict(ok=done, steps=0, mm=0.) if effective else branches[pick]
    return dict(seed=r["seed"], A=r["A"], case=r["case"], truth=f["truth"], ok=done,
                pred=held, state=d["state"], confidence=d["confidence"], p=d["p"],
                hand_mm=f["frames"][-1][0], known=known, reject=not known,
                fail_reject=not done and not known,
                released=known and held, false_release=known and held and not done,
                false_recovery=known and not held and done, decision_changed=effective != legacy,
                action=pick, retry=not effective, missing=not done and effective,
                missed_rescuable=not done and effective and any(branches[k]["ok"] for k in MOVES),
                extra=done and not effective, rescued=not done and b["ok"], lost=done and not b["ok"],
                final=b["ok"], fixed=done if effective else branches["relocate"]["ok"],
                steps=b["steps"], mm=b["mm"], utility=float(b["ok"]) - .05 * b["steps"] / 250 - .02 * b["mm"] / 1000)


def stats(rows):
    n = len(rows)
    ok = count(rows, "ok")
    failed = n - ok
    keys = ("known", "reject", "fail_reject", "released", "false_release", "false_recovery",
            "decision_changed", "retry", "missing", "missed_rescuable", "extra", "rescued",
            "lost", "final", "fixed", "steps")
    d = {k: count(rows, k) for k in keys}
    assert ok + d["rescued"] - d["lost"] == d["final"]
    roots = {r["seed"] for r in rows if not r["ok"]}
    bad = {r["seed"] for r in rows if r["false_release"]}
    # Bernoulli unit = an affected layout with >=1 erroneous release. This is
    # not the per-failure upper bound under independent episodes.
    upper = (1. if len(roots) == len(bad) else float(betaincinv(
        len(bad) + 1, len(roots) - len(bad), .95))) if roots else None
    return dict(n=n, ok=ok, failed=failed, failed_layouts=len(roots), false_layouts=len(bad),
                layout_upper95=upper, coverage=rate(d["known"], n),
                release_error=rate(d["false_release"], failed),
                release_contamination=rate(d["false_release"], d["released"]),
                intervention_error=rate(d["false_recovery"], ok),
                mean_mm=float(np.mean([r["mm"] for r in rows])),
                mean_utility=float(np.mean([r["utility"] for r in rows])), **d)


def exact_flip(x):
    dist = {0: 1}
    for v in x:
        if v == 0:
            continue
        new = {}
        for s, n in dist.items():
            for t in (s + int(v), s - int(v)):
                new[t] = new.get(t, 0) + n
        dist = new
    return sum(n for t, n in dist.items() if abs(t) >= abs(int(sum(x)))) / sum(dist.values())


def contrasts(panels):
    out = {}
    ref = panels["Vobs"]
    ids = sorted({r["seed"] for r in ref})
    draws = np.random.default_rng(BOOT).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 20000)
    for endpoint, denom in (("false_release", lambda r: not r["ok"]),
                            ("false_recovery", lambda r: r["ok"]), ("final", lambda r: True)):
        n = np.array([sum(denom(r) for r in ref if r["seed"] == s) for s in ids])
        den = draws @ n
        group = {}
        for key in CONTROLS:
            pairs = list(zip(ref, panels[key]))
            assert all((a["seed"], a["A"]) == (b["seed"], b["A"]) for a, b in pairs)
            delta = np.array([sum(int(a[endpoint]) - int(b[endpoint])
                                  for a, b in pairs if a["seed"] == s) for s in ids])
            boot = (draws @ delta)[den > 0] / den[den > 0]
            group[key] = dict(diff=int(delta.sum()), denominator=int(n.sum()),
                              pp=float(100 * delta.sum() / n.sum()), p=exact_flip(delta),
                              positive_layouts=int((delta > 0).sum()), negative_layouts=int((delta < 0).sum()),
                              ci95_pp=np.percentile(100 * boot, [2.5, 97.5]).tolist() if np.ptp(boot) else None)
        lo = 0.
        for i, v in enumerate(sorted(group.values(), key=lambda x: x["p"])):
            lo = max(lo, min(1., (len(group) - i) * v["p"]))
            v["holm"] = lo
        out[endpoint] = group
    return out


def test():
    lock = V.load(LOCK)
    check_hashes(lock["hashes"])
    assert lock["methods"] == list(METHODS)
    started = now()
    rows = [json.loads(line) for line in TEST.open()]
    verify_panel(rows, ["test"])
    assert len(rows) == 240
    choices = [recorded(r) for r in rows]
    observer = V.Frozen()
    for r in rows:
        check_old(r["first"], observer)
    cal = lock["calibration"]
    predictions, latency, details, scores = {}, {}, [], []
    for name in METHODS:
        decisions, times = [], []
        for r in rows:
            t = time.perf_counter_ns()
            decisions.append(decision(observer, r["first"]["frames"], name, cal))
            times.append((time.perf_counter_ns() - t) / 1e6)
        latency[name] = dict(zip(("p50", "p95"), np.percentile(times, [50, 95]).tolist()))
        predictions[name] = decisions
    report = dict(locked_sha=sha(LOCK), started=started, input_sha=sha(TEST),
                  methods=METHODS, classes=V.CLASSES, latencies_ms=latency, cutoffs=cal,
                  levels={}, classification={}, by_case={}, effects={}, by_speed={},
                  interpretation="Known outcomes exclude abstentions for gate counts. For recovery outcomes, abstention falls back to Old. First attempt only. Precomputed sensor features, not camera-to-action timing.")
    for level in LEVELS:
        panels = {}
        for name, d in predictions.items():
            top = sorted(range(len(rows)), key=lambda i: -d[i]["confidence"])
            retained = set(top[:int(math.ceil(.9 * len(top)))])
            known = [level == "all" or (level == "locked" and not t["unknown"])
                     or (level == "top90" and i in retained) for i, t in enumerate(d)]
            panel = [dict(level=level, group=name, **outcomes(r, t, k, a))
                     for r, t, k, a in zip(rows, d, known, choices)]
            panels[name] = panel
            details.extend(panel)
            scores.append(dict(level=level, group=name, **stats(panel)))
            if level == "all":
                report["classification"][name] = classification(panel)
                report["by_case"][name] = {c: stats([r for r in panel if r["case"] == c])
                                            for c in sorted({r["case"] for r in panel})}
                report["by_speed"][name] = {str(a): stats([r for r in panel if r["A"] == a])
                                             for a in (7, 10)}
            if name == "Old" and level == "all":
                assert all(r["action"] == next(v["action"] for v in row["votes"]["INTACT"]
                           if v["sd"] == 601) for r, row in zip(panel, rows))
        report["levels"][level] = {name: stats(p) for name, p in panels.items()}
        report["effects"][level] = contrasts(panels)
    repeats = [(r["branches"]["relocate"], r["repeat"]["relocate"])
               for r in rows if "relocate" in r["repeat"]]
    report["repeat"] = dict(n=len(repeats), changed=sum(x["ok"] != y["ok"] for x, y in repeats),
                            median_abs_mm=float(np.median([abs(x["mm"] - y["mm"]) for x, y in repeats])))
    table(V.OUT / "metrics.csv", scores)
    table(V.OUT / "decisions.csv", details)
    write(V.OUT / "summary.json", report)
    for s in scores:
        print(*(s[k] for k in ("level", "group", "known", "false_release", "false_recovery",
                               "reject", "missing", "extra", "rescued", "lost", "final", "fixed")))
    print("VOBS_TEST_COMPLETE", now())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "test"))
    args = parser.parse_args()
    freeze() if args.action == "freeze" else test()
