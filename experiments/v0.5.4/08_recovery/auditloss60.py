"""CPU shadow audit on four untouched off batches. No writes.

python -B src/auditloss60.py RUN1 RUN2 RUN3 RUN4 [--rows]
Run names are subfolders of runs/. Pass --rows for one record per color.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import obscheck59 as ref
from gripplus59 import GripPlus59
from loss60 import Loss60
from obscheck59 import read, require


START, STOP = 23, 32
LOST = ("empty", "slip")
RISK = LOST + ("dip",)
METHODS = ("old", "new")


def replay(c, checks):
    """Consume only the packet clock and measured components of evidence."""
    sensors = GripPlus59(int(c != 1), c), Loss60(int(c != 1), c)
    require(len(checks) == STOP+1, "truncated attempt", c)
    for u, v in enumerate(checks):
        e = v["evidence"]
        require(v["c"] == c and v["u"] == u and not v.get("trigger", False), "clock", c, u)
        x = (e["height_mm"], e["jaw"], e["front_score"],
             150. if e["gap_mm"] is None else e["gap_mm"], e["nearest_mm"], e["offset_y_mm"],
             e["pad"], e["edge"])
        require(np.isfinite(x).all() and type(e["wrist_valid"]) is bool, "invalid sensor", c, u)
        old, new = [s._update(u, *x, e["wrist_valid"]) for s in sensors]
        require(new["label"] == v["label"] and new["evidence"]["base_label"] == old["label"],
                "observer mismatch", c, u)
        yield dict(old=old["label"], new=new["label"])


def attempt(name, i, seed, c, tr, arm, block):
    start = ref.ANCHORS[c] + 4
    base, = [v for v in tr[start]["meta"]["active"] if v["c"] == c]
    target = "goal" in base
    checks = []
    for r in tr:
        for v in r["meta"]["checks"]:
            if v["c"] == c:
                require(r["q"] == start+len(checks), name, i, c, "check clock")
                checks.append(v)
    labels = list(replay(c, checks))
    a = int(c != 1)
    item = dict(run=name, seed=seed, slot=i, c=c, color=ref.COLORS[c], arm=a, target=target)
    if not target:
        return item
    frames = []
    for u in range(20, STOP+1):
        q = start + u
        step = q*5
        measured = arm[step-1]
        np.testing.assert_allclose(tr[q]["obs"], measured, atol=1.e-5, rtol=0)
        hand = measured[7*a:7*a+7]
        e = checks[u]["evidence"]
        height = (ref._tcp(hand[None])[0, 2]+.220)*1000.
        require(abs(float(hand[6])-e["jaw"]) < 1.e-4 and abs(height-e["height_mm"]) < .01,
                name, i, c, u, "sensor clock")
        # Physical evidence is used only for scoring, after both observers ran.
        m = ref.reference(arm[:step], block[:step], c, q, ref.ANCHORS[c])
        frames.append(dict(u=u, step=step, truth=m["truth"], **labels[u]))
    slip = m["first_slip"]
    closed_at = uninterrupted = False
    if slip is not None:
        jaw = arm[m["first_proof"]-1:slip, 7*a+6]
        closed_at, uninterrupted = bool(jaw[-1] < 3.2), bool(np.all(jaw < 3.2))
    item.update(first_slip_step=slip, closed_at_slip=closed_at,
                closed_through_slip=uninterrupted, first_dip_step=m["first_dip"], frames=frames)
    return item


def batch(name, root=Path("runs")):
    require(name and Path(name).name == name and name not in (".", ".."), "run name", name)
    d = root/name
    cfg = read(d/"config.json")
    j = cfg["job"]
    require(j["op"] == "eval" and j["method"] == "off" and j["recover"] is False
            and not j.get("fault") and not j.get("perturb") and j["time"] == "base"
            and j["source"] == "Full" and j["sd"] == 601 and j["packets"] == 118
            and len(j["seeds"]) == 10 and abs(cfg["dt"]-1/30) < 1.e-7, name, "expected off")
    with np.load(d/"state.npz", allow_pickle=False) as f:
        arm, objects, done = f["arm"], f["objects"], f["done"]
    require(arm.shape == (590,10,14) and objects.shape[:2] == (590,10)
            and done.shape[:2] == (590,10) and not done.any()
            and np.isfinite(arm).all() and np.isfinite(objects).all(), name, "states/reset")
    traces = [[] for _ in j["seeds"]]
    with (d/"trace.jsonl").open() as stream:
        for r in map(json.loads, stream):
            i, q, meta = r["i"], r["q"], r["meta"]
            require(0 <= i < 10 and q == len(traces[i]) and meta["moves"] == []
                    and meta["retries"] == [] and not meta.get("choices")
                    and not meta.get("challenge") and not meta.get("guard"), name, i, q, "intervention")
            traces[i].append(r)
    for i, tr in enumerate(traces):
        require(len(tr) == 118, name, i, "length")
        for c, color in enumerate(ref.COLORS):
            block = objects[:, i, cfg["objects"].index(color+"_brick")]
            yield attempt(name, i, j["seeds"][i], c, tr, arm[:, i], block)


def window(row):
    return [f for f in row["frames"] if START <= f["u"] <= STOP]


def first(frames, key, classes):
    return next((f for f in frames if f[key] in classes), None)


def delays(values):
    return dict(n=len(values), median=median(values) if values else None,
                max=max(values, default=None), steps=sorted(values))


def decisions(rows, key, classes):
    """One opportunity per attempt. Unknown-at-alert stays separate from errors."""
    hits = Counter()
    confusion = {k:Counter() for k in ref.CLASSES}
    count = Counter()
    lags, physical = [], []
    for r in rows:
        frames = window(r)
        event = first(frames, key, classes)
        live = event is not None
        loss = live and event[key] in LOST
        true_now = live and event["truth"] in LOST
        if live:
            count["first"] += 1
            confusion[event["truth"]][event[key]] += 1
            count["loss"] += int(loss)
            count["dip_report"] += int(not loss)
            count["dip_report_without_dip"] += int(not loss and event["truth"] != "dip")
            count["dip_report_unknown"] += int(not loss and event["truth"] == "unknown")
            count["loss_on_held_or_dip"] += int(loss and event["truth"] in ("held","dip"))
            count["loss_on_dip"] += int(loss and event["truth"] == "dip")
            count["loss_on_unknown"] += int(loss and event["truth"] == "unknown")
            count["loss_before_later_separation"] += int(loss and not true_now and
                any(f["u"] > event["u"] and f["truth"] in LOST for f in frames))
            count["premature_confirmed_false"] += int(loss and event["truth"] in ("held","dip")
                and any(f["u"] > event["u"] and f["truth"] in LOST for f in frames))
            if loss and true_now:
                start = first(frames, "truth", (event["truth"],))
                lags.append(event["step"]-start["step"])
                if event["truth"] == "slip":
                    physical.append(event["step"]-r["first_slip_step"])
        for tag, truth in (("empty","empty"), ("slip","slip"), ("closed_slip","slip")):
            if tag == "closed_slip" and not r["closed_through_slip"]:
                continue
            if first(frames, "truth", (truth,)) is None:
                continue
            hits[tag+"_n"] += 1
            ok = loss and event["truth"] == truth
            hits[tag+"_hit"] += int(ok)
            hits[tag+"_named"] += int(ok and event[key] == truth)
            hits[tag+"_no_alert"] += int(not live)
            hits[tag+"_miss"] += int(not ok)
    return dict(first=count["first"], loss=count["loss"], dip_report=count["dip_report"],
                dip_report_without_dip=count["dip_report_without_dip"],
                dip_report_unknown=count["dip_report_unknown"],
                false_loss=count["loss_on_held_or_dip"], loss_on_dip=count["loss_on_dip"],
                loss_on_unknown=count["loss_on_unknown"],
                premature_confirmed_false=count["premature_confirmed_false"],
                loss_before_later_separation=count["loss_before_later_separation"],
                attempts=hits, truth_by_report=confusion, lag_from_observable=delays(lags),
                slip_lag_from_physics=delays(physical))


def summary(items):
    rows = [r for r in items if r["target"]]
    ticks = [f for r in rows for f in window(r)]
    def model(key):
        early = [first([f for f in r["frames"] if f["u"]<START], key, RISK) for r in rows]
        dips = [r for r in rows if first(window(r), key, ("dip",))]
        return dict(first_risk=decisions(rows, key, RISK), first_loss=decisions(rows, key, LOST),
                    pre_window_advice=Counter(f["truth"] for f in early if f),
                    ticks={k:Counter(f[key] for f in ticks if f["truth"] == k) for k in ref.CLASSES},
                    dip_reported_attempts=len(dips),
                    dip_matched_attempts=sum(any(f["truth"] == f[key] == "dip" for f in window(r))
                                             for r in dips),
                    dip_no_physical_episode=sum(r["first_dip_step"] is None for r in dips))
    return dict(layouts=len({r["seed"] for r in items}), attempts=len(items), targets=len(rows),
                skipped=len(items)-len(rows), decision_ticks=len(ticks), tick_truth=Counter(f["truth"] for f in ticks),
                end_truth=Counter(window(r)[-1]["truth"] for r in rows),
                ever_in_window={k:sum(first(window(r),"truth",(k,)) is not None for r in rows)
                                for k in ref.CLASSES},
                slips_through_u32=sum(r["first_slip_step"] is not None for r in rows),
                closed_at_slip=sum(r["closed_at_slip"] for r in rows),
                continuously_closed=sum(r["closed_through_slip"] for r in rows),
                physical_dips_through_u32=sum(r["first_dip_step"] is not None for r in rows),
                **{key:model(key) for key in METHODS})


def audit(names, include_rows=False, root=Path("runs")):
    require(len(names) == len(set(names)) == 4, "four distinct off batches")
    items = [item for name in names for item in batch(name, root)]
    require(len(items) == len({(r["seed"],r["c"]) for r in items}) == 120, "layout coverage")
    out = summary(items)
    require(out["layouts"] == 40 and out["decision_ticks"] == 10*out["targets"], "coverage")
    out.update(runs=names, protocol=dict(
        source="Off-policy replay of untouched off runs. No recovery outcome is inferred.",
        clock="u0..32 measured evidence. Decisions u23..32 inclusive. u20..22 advisory only.",
        first_risk="Online priority: first empty, slip or dip consumes the single opportunity.",
        first_loss="Secondary: ignore dip proposals when selecting the first empty or slip.",
        denominators="One attempt per state seen at any decision time. A changing state may enter two denominators.",
        hit="First proposal is empty/slip while that physical state holds. Miss includes premature or dip proposals.",
        closed_slip="All measured jaws below 3.2 from proof through first slip. Counts require a sampled slip.",
        false_loss="First empty/slip on held or dip. Unknown separate. Dip reports without dip include unknown.",
        latency="Control steps at 30 Hz. Observable delay starts at first sampled same state in window. "
                "Slip physical delay starts at first three-step separation after grip, possibly before u23.",
        truth="Kinematic prefixes per obscheck59, never supplied to either verifier. Arm 0 left, 1 right."))
    if include_rows:
        out["rows"] = items
    return out


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("runs", nargs=4)
    args.add_argument("--rows", action="store_true")
    opt = args.parse_args()
    print(json.dumps(audit(opt.runs, opt.rows), indent=2, allow_nan=False))
