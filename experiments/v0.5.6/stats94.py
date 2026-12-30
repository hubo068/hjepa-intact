"""Frozen paired Robot92 screen, consuming audit93.verify(jobs)["records"].

Positive deltas favor the first policy. One sign per root is flipped jointly
for both training seeds. Intervals are marginal, not simultaneous. Only the
six event tests enter the Holm family. Other scores are descriptive.
"""
import random

import numpy as np
from stats82 import BOOTSTRAPS, RNG_SEED, METRICS, _counts, _effect, _holm, _integer, _panel


# Independent copy of the preregistration. The regression test checks robot92
# without importing either its Torch code or the Isaac environment.
ONLINE = ("Abs", "Hand", "BC", "I00", "Split", "NoFwd", "NoLocal", "GoalOnly",
          "TwoHeads", "Matched", "Direct2", "Copy2")
SEEDS = (3072, 3073)
TESTS = ("Hand-Split", "Hand-I00", "Hand-BC", "Hand-NoFwd", "Hand-NoLocal", "Direct2-Copy2")
MODE = {"Direct2": "two", "Copy2": "copy"}
LAYOUTS = random.Random(569301).sample(range(101000000, 104000000), 20)
PANELS = (frozenset(LAYOUTS[:10]), frozenset(LAYOUTS[10:]))
PACKETS = 114


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _batches(records):
    """Verify that a batch represents exactly one scheduled ten-root panel."""
    seen, jobs = set(), {}
    for r in records:
        job = r["job"]
        _require(isinstance(job, str) and job and job not in seen, "invalid or duplicate job")
        seen.add(job)
        rows = r["rows"]
        _require(len(rows) == 10, "incomplete panel")
        g, s = rows[0]["group"], rows[0]["training"]
        _require(g in ONLINE and s in SEEDS and all(
            (v["group"], v["training"]) == (g, s) for v in rows), "unplanned or mixed batch")
        roots = frozenset(v["seed"] for v in rows)
        _require(roots in PANELS, "unplanned, repeated or mixed roots")
        key = (g, s, PANELS.index(roots))
        _require(key not in jobs, "duplicate panel")
        jobs[key] = r
        mode = MODE.get(g, "one")
        expected = [1140, 0] if mode == "one" else [570, 570]
        _require(r["use"] == mode and r["selected"] == expected, "packet schedule mismatch")
        latency = np.asarray(r["latency_ms"], float)
        _require(latency.shape == (PACKETS,) and np.isfinite(latency).all()
                 and (latency >= 0).all(), "invalid batch latency")
        for v in rows:
            _require(v["total"] == PACKETS*70 and v["task_edits"] == 0, "unexpected authority")
            _require(all(_integer(v[f]) for f in ("edits", "edit_steps", "edit_fifth"))
                     and v["edit_steps"] <= min(PACKETS*5, v["edits"])
                     and v["edits"] <= v["edit_steps"]*14
                     and v["edit_fifth"] <= min(PACKETS*14, v["edits"]), "invalid projection counts")
    _require(len(jobs) == len(ONLINE)*len(SEEDS)*len(PANELS), "missing planned panel")
    return {g: [jobs[g, s, i] for s in SEEDS for i in range(2)] for g in ONLINE}


def _ops(g, batches):
    rows = sorted((v for r in batches for v in r["rows"]), key=lambda v: (v["seed"], v["training"]))
    # A timing is for a single ten-environment act() call, not ten samples.
    timing = np.concatenate([r["latency_ms"] for r in batches])
    p50, p95, p99 = np.percentile(timing, [50, 95, 99]).tolist()
    latency = dict(n=len(timing), environments=10, p50=p50, p95=p95, p99=p99,
                   over_packet_period=int((timing > 1000*5/30).sum()))
    counts = {k: int(sum(v[k] for v in rows))
              for k in ("edits", "total", "edit_steps", "edit_fifth", "task_edits", "strict", "home")}
    counts.update(edit_rate=counts["edits"]/counts["total"], steps=len(rows)*PACKETS*5,
                  fifth_total=len(rows)*PACKETS*14, min_mm=min(float(v["min_mm"]) for v in rows),
                  near_episodes=sum(bool(v["near"]) for v in rows))
    # For Abs, "change" measures magnitude from zero, not a reference correction.
    means = {k: float(np.mean([v[k] for v in rows])) for k in ("wrist_gap", "change_mm", "change_jaw")}
    colors = {c: {k: sum(bool(v["pieces"][c][k]) for v in rows) for k in
                  ("pickup", "transport", "event", "passed", "empty", "dip", "slip", "separated")}
              for c in ("red", "yellow", "green")}
    return dict(n=len(rows), packets=len(rows)*PACKETS, use=MODE.get(g, "one"),
                selected=np.sum([r["selected"] for r in batches], axis=0).tolist(),
                latency_ms=latency, actor_max=max(float(r["actor"]) for r in batches),
                axes_min=min(int(r["axes"]) for r in batches), colors=colors,
                reference="zero" if g == "Abs" else "Hand25", **means, **counts)


def analyze(records):
    batches = _batches(records)
    roots = sorted(LAYOUTS)
    rows = [v for group in batches.values() for r in group for v in r["rows"]]
    raw = _panel(rows, roots, SEEDS, ONLINE)
    n, pairs = len(roots), len(roots)*len(SEEDS)
    boot = np.random.default_rng(RNG_SEED).integers(n, size=(BOOTSTRAPS, n))
    totals = {g: dict(zip(METRICS, a.sum((0, 1)).tolist())) for g, a in raw.items()}
    rates = {g: {k: v/pairs for k, v in scores.items()} for g, scores in totals.items()}
    event = METRICS.index("event")
    by_layout = {str(r): {g: int(a[i, :, event].sum()) for g, a in raw.items()}
                 for i, r in enumerate(roots)}
    by_training = {}
    for j, seed in enumerate(SEEDS):
        by_training[str(seed)] = dict(counts={
            g: dict(zip(METRICS, a[:, j].sum(0).tolist())) for g, a in raw.items()}, event={})
    tests = {}
    for name in TESTS:
        a, b = name.split("-")
        d = raw[a][:, :, event] - raw[b][:, :, event]
        tests[name] = _effect(d, roots, boot, True)
        for j, seed in enumerate(SEEDS):
            votes = d[:, j]
            by_training[str(seed)]["event"][name] = dict(delta=float(votes.mean()), **_counts(votes))
    _holm(tests)
    return dict(layouts=n, seeds=roots, training=list(SEEDS), pairs=pairs, episodes=len(rows),
                counts=totals, groups=rates, tests=tests, primary="event", family="primary_holm_6",
                by_training=by_training, by_layout=by_layout,
                ops={g: _ops(g, v) for g, v in batches.items()},
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))
