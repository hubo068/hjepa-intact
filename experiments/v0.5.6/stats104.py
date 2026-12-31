"""Supplement III. All sign flips, resampling and interaction estimates use layouts.

The seven event contrasts are the sole confirmatory family. Development
loss-factor estimates combine six new arms with two frozen reference arms.
The four conditional comparisons per factor are repeated measures.
"""
from itertools import product
import re

import numpy as np

from stats82 import (BOOTSTRAPS, RNG_SEED, METRICS, _counts, _effect, _holm,
                     _panel, _unique)
from stats94 import _ops, _require
from stats96 import CUBE as OLD_CUBE, MAIN as OLD_MAIN, _batches, _red_summary


MAIN = ("Stable", "StableNoF", "StableNoI", "StableNone", "C101", "Split", "I00", "BC")
TESTS = tuple("Stable-" + g for g in MAIN[1:])
SEEDS = (3072, 3073, 3074)
DEVGROUPS = ("Swing", "Axis", "Shape", "NoSwing", "NoAxis", "NoShape", "Vis", "Stable")
FACTORS = ("swing", "axis", "shape")
CELLS = dict(zip(product((0, 1), repeat=3),
                 ("C101", "Shape", "Axis", "NoSwing", "Swing", "NoAxis", "NoShape", "Full")))
FIRST = ("views", "robot", "prev", "goals", "ids", "skills")
OUTCOMES = (*METRICS, "pickup", "green_pickup", "yellow_target", "red_slip")


def _boot(n):
    return np.random.default_rng(RNG_SEED).integers(n, size=(BOOTSTRAPS, n))


def _checked(records, roots, groups, seeds):
    """Use the same shard, authority, label and missing-observation checks as II."""
    batches = _batches(records, roots, groups, seeds)
    rows = [r for g in groups for b in batches[g] for r in b["rows"]]
    raw = _panel(rows, roots, seeds, groups)
    # Within a run the physical checker compared the first six arrays to
    # those at the corresponding anchor. Track row order and initial
    # localization as well, so a different panel cannot pass on counts.
    starts, panels = {}, {}
    for batch in records:
        first = batch["first"]
        _require(set(first) == set(FIRST) and all(0 <= first[k] < 1.e-6 for k in FIRST),
                 "first observation mismatch")
        order = tuple(r["seed"] for r in batch["rows"])
        restore = batch["source"]["restore.json"]
        _require(re.fullmatch("[a-f0-9]{64}", restore) is not None, "invalid restore digest")
        signature = order, restore
        _require(panels.setdefault(frozenset(order), signature) == signature,
                 "inconsistent order or restored prefix")
    bank = {}
    for row in rows:
        root = row["seed"]
        red = row["red"]
        start = red["target"], red["initial"]
        _require(starts.setdefault(root, start) == start, "different red starting condition")
        _require(len(row["targets"]) == 3 and all(
            isinstance(row["targets"][j], (bool, np.bool_)) and
            row["pieces"][color]["target"] == row["targets"][j]
            for j, color in enumerate(("red", "yellow", "green"))), "inconsistent target mask")
        _require(all(isinstance(row["pieces"][color][k], (bool, np.bool_)) for color, k in
                     (("red", "slip"), ("green", "pickup"))), "nonboolean engineering outcome")
        bank[row["group"], root, row["training"]] = row
    grid = {k: {g: raw[g][:, :, i] for g in groups} for i, k in enumerate(METRICS)}
    for k, field in (
            ("pickup", lambda r: int(r["red"]["pickup"])),
            ("green_pickup", lambda r: int(r["pieces"]["green"]["pickup"])),
            ("yellow_target", lambda r: int(r["targets"][1])),
            ("red_slip", lambda r: int(r["pieces"]["red"]["slip"])),
            ("miss65", lambda r: r["red"]["ticks"]["65"]["miss"])):
        grid[k] = {g: np.asarray([[field(bank[g, l, t]) for t in seeds] for l in roots])
                   for g in groups}
    return batches, bank, grid, (panels, starts)


def analyze(records, layouts, groups, seeds, tests):
    """Compute the prespecified development or main panel, with no exclusions."""
    roots = _unique(layouts, "layouts", numbers=True)
    seeds = _unique(seeds, "training seeds", numbers=True)
    groups = _unique(groups, "groups")
    tests = list(tests)
    n, pairs = len(roots), len(roots)*len(seeds)
    if tests:
        _require(set(groups) == set(MAIN) and set(tests) == set(TESTS) and
                 len(tests) == len(TESTS), "expected all seven primary contrasts")
        _require(n == 30 and tuple(seeds) == SEEDS, "expected 30 roots and three training seeds")
    else:
        _require(set(groups) == set(DEVGROUPS) and n == 10 and seeds == [3072],
                 "expected the eight-arm developer panel")
    batches, bank, grid, _ = _checked(records, roots, groups, seeds)
    boot = _boot(n)

    def counts(columns):
        return {g: {k: int(grid[k][g][:, columns].sum()) for k in OUTCOMES} for g in groups}

    totals = counts(slice(None))
    rates = {g: {k: v/pairs for k, v in row.items()} for g, row in totals.items()}
    by_training = {str(t): dict(counts=counts(j), event={}, pickup={}) for j, t in enumerate(seeds)}
    by_layout = {str(l): {g: int(grid["event"][g][i].sum()) for g in groups}
                 for i, l in enumerate(roots)}
    comparisons = {"event": {}, "pickup": {}}
    interactions = {}
    for metric, family in comparisons.items():
        cells = grid[metric]
        for name in tests:
            a, b = name.split("-")
            diff = cells[a] - cells[b]
            family[name] = _effect(diff, roots, boot, metric == "event")
            for j, t in enumerate(seeds):
                v = diff[:, j]
                by_training[str(t)][metric][name] = dict(delta=float(v.mean()), **_counts(v))
        if tests:
            d = cells["Stable"] - cells["StableNoF"] - cells["StableNoI"] + cells["StableNone"]
            interactions[metric] = _effect(d, roots, boot, False)
    _holm(comparisons["event"])
    summary = {g: _red_summary([bank[g, l, t]["red"] for l in roots for t in seeds])
               for g in groups}
    ops = {g: _ops(g, batches[g]) for g in groups}
    for g in groups:
        ops[g]["red"] = summary[g]
        del ops[g]["reference"]  # The reference is fixed by the campaign.
    return dict(layouts=n, seeds=roots, training=seeds, pairs=pairs, episodes=len(bank),
                counts=totals, groups=rates, tests=comparisons["event"], pickup_tests=comparisons["pickup"],
                primary="event" if tests else None, family="primary_holm_7" if tests else "descriptive",
                interaction=interactions, factors={}, red=summary, ops=ops,
                by_training=by_training, by_layout=by_layout,
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))


def loss_cube(current, prior):
    """Compare 2^3 combinations of amplitude, axis and difference weighting.

    Inputs are the two verified results, including all other developer arms.
    Only the C101/Full anchor rows and six new loss variants enter the cube.
    Their restore digests describe restore *errors*, not a state hash. The
    run-level audit separately checks the shared anchor and source files.
    """
    roots = _unique(current["statistics"]["seeds"], "layouts", numbers=True)
    _require(len(roots) == 10 and prior["statistics"]["seeds"] == roots,
             "different development layouts")
    _, _, new, prefix = _checked(current["records"], roots, DEVGROUPS, [3072])
    _, _, old, prior_prefix = _checked(prior["records"], roots, OLD_CUBE+OLD_MAIN[:4], [3072])
    _require(prefix == prior_prefix, "cross-run prefix mismatch")
    draws = _boot(len(roots))
    factors = {k: {} for k in FACTORS}
    names = CELLS
    for metric in ("pickup", "event", "miss65", "green_pickup", "yellow_target", "red_slip"):
        cells = {g: (old if g in ("C101", "Full") else new)[metric][g][:, 0]
                 for g in names.values()}
        for i, factor in enumerate(FACTORS):
            contrasts = {}
            for code, off in names.items():
                if code[i] == 0:
                    on = names[code[:i]+(1,)+code[i+1:]]
                    contrasts[on+"-"+off] = cells[on] - cells[off]
            per_root = np.stack(list(contrasts.values())).mean(0)
            ci = np.quantile(per_root[draws].mean(1), [.025, .975])
            factors[factor][metric] = dict(
                delta=float(per_root.mean()), ci=ci.tolist(), pairs=4*len(roots), roots=len(roots),
                conditional={k: float(v.mean()) for k, v in contrasts.items()})
    return dict(layouts=len(roots), seeds=roots, training=[3072], episodes=80, current_episodes=60,
                prior_episodes=20, factors=factors, cells={"".join(map(str, k)): v for k, v in names.items()},
                family="descriptive", bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))
