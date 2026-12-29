"""Offline, per-attempt audit of Grip59. Never imported by the controller.

At q the controller has seen exactly steps 1..5*q, before command 5*q+1.
Select once per color, score only that prefix and never use a retry outcome
as the original failure label. All physical labels are kinematic proxies.
From project root: python -B src/obscheck59.py --calibrate RUN [RUN ...]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from score51 import _tcp


COLORS = ("red", "yellow", "green")
CLASSES = ("held", "dip", "empty", "slip", "unknown")
LOST = ("empty", "slip")
ANCHORS = (0, 28, 56)
RUNS = Path("runs")


def require(condition, *context):
    if not condition:
        raise ValueError(" | ".join(map(str, context)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def center(block):
    q = Rotation.from_quat(block[:, 3:7])
    return block[:, :3] + q.apply([0., 0., .020])


def streak(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def physical(tip, jaw, block, z0, first_step):
    """Use measured movements from the lift onward, ending at the selected snapshot.

    An elevated graze is not enough. Require a full five-step run with
    closed fingers, the correct block close to the hand, and stable relative
    XYZ. A shorter run than the task's 15 steps can still precede a slip.
    All distances below are millimetres. first_step is one based.
    """
    require(len(jaw) >= 5 and tip.shape == block.shape == (len(jaw), 3), "history")
    rel = (block - tip) * 1000.
    gap = np.linalg.norm(rel, axis=1)
    z = (block[:, 2] - z0) * 1000.
    hand = (tip[:, 2] - z0) * 1000.
    weak = (gap < 40.) & (z >= 20.)
    strong = (gap < 25.) & (z >= 20.) & (jaw < 3.2)
    # A proof is recorded at the *end* of its window, never retroactively.
    spans = np.lib.stride_tricks.sliding_window_view(rel, 5, axis=0)
    jitter = np.linalg.norm(spans - spans[:, :, :1], axis=1).max(axis=1)
    proven = np.r_[np.zeros(4, bool), (np.convolve(strong.astype(int), np.ones(5), "valid") == 5)
                   & (jitter <= 8.)]
    apart = gap >= 40.
    near_low = (gap < 25.) & (z < 20.) & (jaw < 3.2)
    retained = (gap < 40.) & (z >= 20.) & (jaw < 3.2)
    # Any recent proof in the same unbroken episode of proximity can
    # support a dip. A later fresh grip does not validate an earlier dip.
    proof = None
    peak = None
    first_slip = first_dip = first_proof = None
    label = "unknown"
    for t in range(len(jaw)):
        if proven[t]:
            if first_proof is None:
                first_proof = first_step + t
            proof = t
            if peak is None or z[t] > z[peak]:
                peak = t
        label = "unknown"
        if t < 2:
            continue
        tail = slice(t - 2, t + 1)
        if apart[tail].all():
            label = "slip" if first_proof is not None else "empty"
            if label == "slip" and first_slip is None:
                first_slip = first_step + t
            proof = peak = None
        elif proof is not None and retained[tail].all():
            label = "held"
        elif peak is not None and near_low[tail].all():
            if z[peak] - z[t] >= 15 and hand[peak] - hand[t] >= 15:
                label = "dip"
                if first_dip is None:
                    first_dip = first_step + t
    high = streak(weak)
    return dict(truth=label, first_proof=first_proof, first_slip=first_slip, first_dip=first_dip,
                prior_hold=first_proof is not None, high_steps=high, strong_steps=streak(strong),
                short_hold=bool(first_proof is not None and high < 15),
                graze=bool(high and first_proof is None), terminal_gap_mm=float(gap[-1]),
                block_mm=float(z[-1]), hand_mm=float(hand[-1]), peak_mm=float(z.max()),
                jaw=float(jaw[-1]))


def reference(arm, block, c, q, anchor):
    # The geometric/full policy has 14 pickup packets before vertical lift.
    # Clock and color are fixed task inputs. No intervention tags set truth.
    lo = 5 * (anchor + 4 + 14)
    end = q * 5
    offset = 7 * int(c != 1)
    require(20 <= lo < end <= len(arm), "decision clock", c, lo, end)
    hand = arm[lo:end, offset:offset + 7]
    z0 = center(block[19:20])[0, 2]
    return physical(_tcp(hand), hand[:, 6], center(block[lo:end]), z0, lo + 1)


def select(trace, c, enabled):
    first = ANCHORS[c] + 4
    pickup = next(v for v in trace[first]["meta"]["active"] if v["c"] == c)
    target = "goal" in pickup
    checks = [(r, v) for r in trace for v in r["meta"]["checks"] if v["c"] == c]
    require(bool(checks), "missing checks", c)
    for u, (r, v) in enumerate(checks):
        require(r["q"] == first + u and u == v["u"] <= 32, "check clock", c, u)
        require(v["label"] in CLASSES and v["recover"] == (v["label"] in LOST), "output", c, u)
        require(v["eligible"] == (20 <= u <= 32 and target and v["recover"]), "eligible", c, u)
        require(v["trigger"] == (enabled and v["eligible"]), "trigger", c, u)
    require(checks[-1][1]["u"] == 32 or checks[-1][1]["trigger"], "early stop", c)
    require(not any(v["trigger"] for _, v in checks[:-1]), "continued past trigger", c)
    candidates = [(r, v) for r, v in checks if v["u"] >= 20]
    # Active runs stop on first trigger. In shadow runs choose the same
    # decision time, even if the alarm later clears without intervention.
    row, decision = next(((r, v) for r, v in candidates if v["recover"]), candidates[-1])
    retries = [r["q"] for r in trace if any(x["c"] == c for x in r["meta"]["retries"])]
    require((retries[0] if retries else None) == (row["q"] if decision["trigger"] else None),
            "retry timing", c)
    return target, row, decision


def inspect(name):
    """One JSON-safe record per first color attempt, including no-target slots."""
    d = RUNS / name
    cfg = read(d / "config.json")
    job = cfg["job"]
    n = len(job["seeds"])
    require(job["time"] == "base" and abs(cfg["dt"] - 1 / 30) < 1e-7, name, "clock")
    with np.load(d / "state.npz") as data:
        arm, objects, done = data["arm"], data["objects"], data["done"]
    require(arm.shape == (5 * job["packets"], n, 14) and not done.any(), name, "reset or length")
    require(np.isfinite(arm).all() and np.isfinite(objects).all(), name, "nonfinite")
    traces = [[] for _ in range(n)]
    with (d / "trace.jsonl").open() as stream:
        for row in map(json.loads, stream):
            i, q = row["i"], row["q"]
            require(q == len(traces[i]), name, "trace", i, q)
            traces[i].append(row)
    require(all(len(t) == job["packets"] for t in traces), name, "incomplete trace")
    result = []
    for i, trace in enumerate(traces):
        for c, color in enumerate(COLORS):
            target, row, observation = select(trace, c, job["recover"])
            q, u = row["q"], observation["u"]
            step = 5 * q
            measured = arm[step - 1, i]
            np.testing.assert_allclose(row["obs"], measured, atol=1e-5, rtol=0)
            side = int(c != 1)
            hand = measured[7 * side:7 * side + 7]
            t = _tcp(hand[None])[0]
            evidence = observation["evidence"]
            require(abs(evidence["jaw"] - hand[6]) < 1e-4 and
                    abs(evidence["height_mm"] - 1000 * (t[2] + .220)) < .01,
                    name, i, color, "sensor timing")
            index = cfg["objects"].index(color + "_brick")
            metrics = reference(arm[:step, i], objects[:step, i, index], c, q, ANCHORS[c])
            if not target:
                metrics["truth"] = "unknown"
            truth = metrics["truth"]
            need = None if truth == "unknown" else truth in LOST
            recover, trigger = observation["recover"], observation["trigger"]
            enabled = job["recover"]
            fault = bool(job.get("fault"))
            injection = ("miss", "slip", "dip")[(i+c+job.get("offset", 0)) % 3] if fault and c != 1 else "none"
            result.append(dict(run=name, slot=i, seed=job["seeds"][i], source=job["source"],
                               sd=job["sd"], split=job["split"], assist=job["assist"], fault=fault,
                               injection=injection, color=color, c=c, a=side, target=target,
                               enabled=enabled, u=u, q=q, step=step, label=observation["label"],
                               recover=recover, eligible=observation["eligible"], trigger=trigger,
                               need=need, false_trigger=bool(trigger and need is False),
                               missed_trigger=bool(enabled and need is True and not trigger),
                               unknown_trigger=bool(trigger and need is None),
                               first_slip_delay_steps=step - metrics["first_slip"]
                               if trigger and truth == "slip" else None,
                               **metrics))
    return result


def _counts(rows):
    observed = [r for r in rows if r["target"]]
    valid = [r for r in observed if r["need"] is not None]
    enabled = [r for r in valid if r["enabled"]]

    def flags(k, subset=observed):
        return sum(bool(r[k]) for r in subset)

    def times(k):
        return dict(sorted(Counter(str(r["u"]) for r in observed if r[k]).items()))

    confusion = {x: {y: 0 for y in CLASSES} for x in CLASSES}
    for r in observed:
        confusion[r["truth"]][r["label"]] += 1
    return dict(n=len(rows), layouts=len({r["seed"] for r in rows}), targets=len(observed),
                no_target=len(rows) - len(observed), adjudicated=len(valid),
                truth_unknown=len(observed)-len(valid),
                pred_unknown=sum(r["label"] == "unknown" for r in observed),
                need=flags("need", valid), no_need=len(valid) - flags("need", valid),
                recover=flags("recover"), true_recover=sum(r["recover"] and r["need"] for r in valid),
                false_recover=sum(r["recover"] and not r["need"] for r in valid),
                missed_recover=sum(not r["recover"] and r["need"] for r in valid),
                unknown_recover=sum(r["recover"] and r["need"] is None for r in observed),
                enabled_need=flags("need", enabled), enabled_no_need=len(enabled) - flags("need", enabled),
                trigger=flags("trigger"), true_trigger=sum(r["trigger"] and r["need"] for r in enabled),
                false_trigger=flags("false_trigger"), missed_trigger=flags("missed_trigger"),
                unknown_trigger=flags("unknown_trigger"), recover_u=times("recover"), trigger_u=times("trigger"),
                short_hold=flags("short_hold"), graze=flags("graze"),
                any_slip=flags("first_slip"), any_dip=flags("first_dip"),
                confusion=confusion)


def summary(rows):
    """Confusion rows are physical states. Unknown states are not forced into FP/FN.

    Never pool natural runs with batches containing deliberate perturbations.
    Untouched colors in an injected batch are kept separately under 'none'.
    """
    rows = list(rows)
    ids = {(r["run"], r["slot"], r["c"]) for r in rows}
    require(len(rows) == len(ids), "repeated attempts")
    panels = {r["fault"] for r in rows}
    if len(panels) > 1:
        return dict(n=len(rows), panels={("injected" if f else "natural"):
                    summary([r for r in rows if r["fault"] == f]) for f in sorted(panels)})
    data = _counts(rows)
    data["panel"] = "injected" if True in panels else "natural"
    if True in panels:
        data["by_injection"] = {k: _counts([r for r in rows if r["injection"] == k])
                               for k in sorted({r["injection"] for r in rows})}
    return data


def calibrate():
    """Regression anchors for the physical labels only. No online prediction implied."""
    groups = {"v054s2_g2_05_sort": (46914659, 46447648),
              "v054s_g1_08_sort": (32151236,),
              "v054s_g0_09_sort": (32286599, 33327641, 33339227)}
    records = {}
    for name, seeds in groups.items():
        d = RUNS / name
        cfg = read(d / "config.json")
        k = cfg["objects"].index("green_brick")
        with np.load(d / "state.npz") as data:
            a, b, stop = data["arm"], data["objects"], data["done"]
        for seed in seeds:
            i = cfg["job"]["seeds"].index(seed)
            require(not stop[:460, i].any(), name, "reset")
            if name.startswith("v054s2"):
                require(read(d / "starts.json")[i][2] == 56, name, "anchor")
                expected = ("slip", "slip")
            else:
                require(cfg["job"]["policy"]["start"][2] == 56, name, "anchor")
                expected = ("dip", "held")
            snapshots = [reference(a[:, i], b[:, i, k], 2, q, 56) for q in (83, 92)]
            require(tuple(v["truth"] for v in snapshots) == expected, name, seed, snapshots)
            records[str(seed)] = dict(pick=snapshots[0], carry=snapshots[1])
    # Four close elevated observations without a sustained lift are a graze.
    p = np.zeros((12, 3))
    p[2:6, 2] = .040
    h = p.copy()
    h[6:, 2] = .080
    x = physical(h, np.full(12, 1.9), p, 0., 1)
    require(x["truth"] == "empty" and x["graze"], "graze sanity check")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    if args.calibrate:
        print(json.dumps(calibrate(), indent=2, allow_nan=False))
    for name in args.runs:
        print(name, json.dumps(summary(inspect(name)), indent=2, allow_nan=False))
