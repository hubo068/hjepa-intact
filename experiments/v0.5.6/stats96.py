"""Cluster-paired checks for the red-block development and held-out cohorts.

An independent unit is a layout, not a policy call, arm, seed or trajectory.
The held-out family contains only the six complete-event comparisons. Pickup,
factorial effects and interactions have descriptive, marginal intervals.
"""
from itertools import product
from numbers import Real

import numpy as np

from stats82 import (BOOTSTRAPS, RNG_SEED, METRICS, _counts, _effect, _holm,
                     _integer, _panel, _unique)
from stats94 import PACKETS, _ops, _require


MAIN = ("Full", "DropF", "DropI", "NoneAux", "Split", "I00", "BC")
TESTS = tuple("Full-"+g for g in MAIN[1:])
CUBE = tuple("C"+"".join(bits) for bits in product("01", repeat=3))
FACTORS = ("loss", "feedback", "goal")
TICKS = ("35", "50", "65", "75", "85")


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x)


def _validate_row(row):
    _require(row["total"] == PACKETS*70 and row["task_edits"] == 0,
             "control authority mismatch")
    _require(all(_integer(row[k]) for k in ("edits", "edit_steps", "edit_fifth"))
             and row["edit_steps"] <= min(PACKETS*5, row["edits"])
             and row["edits"] <= row["edit_steps"]*14
             and row["edit_fifth"] <= min(PACKETS*14, row["edits"]),
             "invalid safety projection counts")
    _require(all(_finite(row[k]) and row[k] >= 0
                 for k in ("wrist_gap", "change_mm", "change_jaw", "min_mm")),
             "invalid action diagnostic")
    red = row["red"]
    _require(isinstance(red["pickup"], (bool, np.bool_))
             and red["pickup"] == row["pieces"]["red"]["pickup"]
             and red["target"] == bool(row["targets"][0]), "red label mismatch")
    first, end = red["first_pickup"], red["confirmed"]
    _require((_integer(first) and 21 <= first <= 121 and end == first+14)
             if red["pickup"] else (first is None and end is None), "pickup timing mismatch")
    t = red["crossing"]
    _require(t is None or (_integer(t) and 21 <= t <= 290), "invalid closure step")
    for k in ("miss", "vertical", "guard", "track", "offset", "stale", "initial"):
        available = ((t is not None or k == "initial")
                     and (red["target"] or k not in ("initial", "offset", "stale")))
        v = red[k]
        _require((_finite(v) and (k == "vertical" or v >= 0)) if available else v is None,
                 "invalid red diagnostic "+k)
    for k in TICKS:
        d = red["ticks"][k]
        _require(_finite(d["miss"]) and d["miss"] >= 0 and _finite(d["dz"]),
                 "invalid fixed-step distance")


def _batches(records, roots, groups, seeds):
    """Require ten-slot shards and common panel membership across policies."""
    _require(len(roots) % 10 == 0, "incomplete layout panel")
    jobs = set()
    batches = {g: [] for g in groups}
    partition = {(g, s): set() for g in groups for s in seeds}
    for batch in records:
        name, rows = batch["job"], batch["rows"]
        _require(isinstance(name, str) and name and name not in jobs, "invalid or duplicate job")
        jobs.add(name)
        _require(len(rows) == 10, "incomplete batch")
        key = rows[0]["group"], rows[0]["training"]
        _require(key in partition and all((r["group"], r["training"]) == key for r in rows),
                 "mixed or unassigned batch")
        panel = frozenset(r["seed"] for r in rows)
        _require(len(panel) == 10 and panel not in partition[key], "repeated batch or root")
        partition[key].add(panel)
        _require(batch["use"] == "one" and batch["selected"] == [PACKETS*10, 0],
                 "unexpected action prefix")
        times = np.asarray(batch["latency_ms"], float)
        _require(times.shape == (PACKETS,) and np.isfinite(times).all() and (times >= 0).all(),
                 "invalid latency")
        _require(_integer(batch["axes"]) and batch["axes"] <= 70 and _finite(batch["actor"]),
                 "invalid replay summary")
        for row in rows:
            _validate_row(row)
        batches[key[0]].append(batch)
    panels = partition[groups[0], seeds[0]]
    _require(len(panels)*10 == len(roots) and all(x == panels for x in partition.values()),
             "missing or inconsistent ten-layout panels")
    return {g: sorted(v, key=lambda b: b["job"]) for g, v in batches.items()}


def _red_summary(rows):
    """Keep all episodes in the denominator, condition timing only on actual events."""
    def median(values):
        valid = [x for x in values if x is not None]
        return float(np.median(valid)) if valid else None

    fields = ("initial", "crossing", "miss", "vertical", "guard", "track",
              "offset", "stale", "first_pickup", "confirmed")
    ticks = {t: {k: median(v["ticks"][t][k] for v in rows) for k in ("miss", "dz")}
             for t in TICKS}
    return dict(n=len(rows), target=sum(bool(v["target"]) for v in rows),
                pickup=sum(bool(v["pickup"]) for v in rows),
                closed=sum(v["crossing"] is not None for v in rows),
                targeted_closed=sum(v["offset"] is not None for v in rows),
                ticks=ticks, **{k: median(v[k] for v in rows) for k in fields})


def _factor_effects(values, boot):
    # Pair within each (layout, seed, other two bits) before averaging. A
    # positive miss65 effect means larger XY error. No sign test is run here.
    result = {}
    for bit, factor in enumerate(FACTORS, 1):
        pairs = [(g[:bit]+"1"+g[bit+1:], g) for g in CUBE if g[bit] == "0"]
        result[factor] = {}
        for metric, grid in values.items():
            contrasts = np.stack([grid[on]-grid[off] for on, off in pairs])
            per_root = contrasts.mean((0, 2))
            interval = np.quantile(per_root[boot].mean(1), [.025, .975])
            result[factor][metric] = dict(
                delta=float(per_root.mean()), ci=interval.tolist(),
                pairs=int(contrasts.size), roots=len(per_root),
                conditional={on+"-"+off: float(d.mean()) for (on, off), d in zip(pairs, contrasts)})
    return result


def analyze(records, layouts, groups, seeds, tests):
    """Recompute summaries solely from audited rows and the frozen assignment.

    In rows, seed denotes the root layout and training the training seed.
    Counts and votes refer to runs. Top-level wins/losses/ties in each
    contrast refer to the net gain summed over seeds within each layout.
    """
    roots = _unique(layouts, "layouts", numbers=True)
    seeds = _unique(seeds, "training seeds", numbers=True)
    groups = _unique(groups, "groups")
    tests = list(tests)
    if tests:
        _require(set(groups) == set(MAIN) and len(tests) == len(TESTS)
                 and set(tests) == set(TESTS), "unexpected primary family")
    else:
        _require(set(CUBE) <= set(groups) and not set(MAIN) <= set(groups),
                 "expected all eight development cells")
    batches = _batches(records, roots, groups, seeds)
    rows = [r for g in groups for b in batches[g] for r in b["rows"]]
    raw = _panel(rows, roots, seeds, groups)
    red = {(r["group"], r["seed"], r["training"]): r["red"] for r in rows}
    n, pairs = len(roots), len(roots)*len(seeds)
    boot = np.random.default_rng(RNG_SEED).integers(n, size=(BOOTSTRAPS, n))
    grid = {k: {g: raw[g][:, :, i] for g in groups} for i, k in enumerate(METRICS)}
    for k, key in (("pickup", lambda v: int(v["pickup"])),
                   ("miss65", lambda v: v["ticks"]["65"]["miss"])):
        grid[k] = {g: np.asarray([[key(red[g, l, s]) for s in seeds] for l in roots]) for g in groups}

    def counts(columns):
        return {g: {k: int(grid[k][g][:, columns].sum()) for k in (*METRICS, "pickup")}
                for g in groups}

    totals = counts(slice(None))
    rates = {g: {k: v/pairs for k, v in row.items()} for g, row in totals.items()}
    by_training = {str(s): dict(counts=counts(j), event={}, pickup={}) for j, s in enumerate(seeds)}
    by_layout = {str(l): {g: int(grid["event"][g][i].sum()) for g in groups}
                 for i, l in enumerate(roots)}
    contrasts = {"event": {}, "pickup": {}}
    interactions = {}
    for metric, family in contrasts.items():
        cells = grid[metric]
        for name in tests:
            a, b = name.split("-")
            diff = cells[a]-cells[b]
            family[name] = _effect(diff, roots, boot, metric == "event")
            for j, s in enumerate(seeds):
                v = diff[:, j]
                by_training[str(s)][metric][name] = dict(delta=float(v.mean()), **_counts(v))
        if tests:
            d = cells["Full"]-cells["DropF"]-cells["DropI"]+cells["NoneAux"]
            interactions[metric] = _effect(d, roots, boot, False)
    _holm(contrasts["event"])
    factors = {} if tests else _factor_effects({k: grid[k] for k in ("pickup", "event", "miss65")}, boot)
    summary = {g: _red_summary([red[g, l, s] for l in roots for s in seeds]) for g in groups}
    ops = {g: _ops(g, batches[g]) for g in groups}
    for g in groups:
        ops[g]["red"] = summary[g]
        # _ops was designed for an older cohort. The control configuration
        # in this study must be read from the plan, not guessed from the name.
        del ops[g]["reference"]
    return dict(layouts=n, seeds=roots, training=seeds, pairs=pairs, episodes=len(rows),
                counts=totals, groups=rates, tests=contrasts["event"], pickup_tests=contrasts["pickup"],
                primary="event" if tests else None, family="primary_holm_6" if tests else "descriptive",
                interaction=interactions, factors=factors, red=summary, ops=ops,
                by_training=by_training, by_layout=by_layout,
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))
