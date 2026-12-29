"""Matched V0.5.4 follow-up analysis. One independent unit per complete layout.

The estimand is Full minus one comparator, averaged over three fixed training
seeds. Sign flips and bootstrap resampling each move an entire layout at once.
The single geometry result is reused as a reference, never counted as 3 runs.
"""
from numbers import Integral

import numpy as np

TRAINING_SEEDS = (601, 602, 603)
BASELINES = ("Geo", "End", "BC", "Head")
REPLICATES = {"Geo": (0,), **{name: TRAINING_SEEDS for name in (*BASELINES[1:], "Full")}}
CELLS = frozenset((name, sd) for name, sds in REPLICATES.items() for sd in sds)
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 590541


def _panel(rows, field):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of complete layout records")
    if not isinstance(field, str) or not field or field in ("seed", "source", "sd"):
        raise ValueError("expected a distinct binary outcome field")
    panel = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not {"seed", "source", "sd", field}.issubset(row):
            raise ValueError(f"row {i} lacks design or outcome fields")
        seed, source, sd = row["seed"], row["source"], row["sd"]
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in (seed, sd)):
            raise ValueError(f"row {i} requires integer layout and training seeds")
        seed, sd = int(seed), int(sd)
        if not isinstance(source, str) or (source, sd) not in CELLS:
            raise ValueError(f"row {i} has an unsupported source or training seed")
        if type(row[field]) is not bool:
            raise ValueError(f"row {i} requires literal bool for {field}")
        observations = panel.setdefault(seed, {})
        if (source, sd) in observations:
            raise ValueError(f"duplicate cell on layout {seed}, {source}, {sd}")
        observations[source, sd] = row[field]
    seeds = sorted(panel)
    for seed in seeds:
        missing = CELLS.difference(panel[seed])
        if missing:
            raise ValueError(f"incomplete layout {seed}, missing {sorted(missing)}")
    arrays = {name: np.asarray([[panel[seed][name, sd] for sd in sds] for seed in seeds],
                               dtype=np.int8) for name, sds in REPLICATES.items()}
    return seeds, arrays


def _exact(delta_hits):
    """Two-sided exact sign-flip P(|sum signs*d| >= |observed sum|).

    A flip of weight w changes the sum by 2*w. Count just the upper tail by
    subset-sum DP, then double by symmetry unless the observed sum is zero.
    This retains nonuniform magnitudes and uses unbounded integer counts.
    """
    d = [int(x) for x in delta_hits if x]
    observed = abs(sum(d))
    if observed == 0:
        return 1.0
    limit = (sum(map(abs, d)) - observed) // 2
    counts = [1] + [0] * limit
    reachable = 0
    for weight in map(abs, d):
        reachable = min(limit, reachable + weight)
        for j in range(reachable, weight-1, -1):
            counts[j] += counts[j-weight]
    return (2*sum(counts)) / (1 << len(d))


def _holm(p):
    adjusted, previous = {}, 0.
    for rank, key in enumerate(sorted(p, key=p.get)):
        previous = max(previous, min(1., (len(p)-rank)*p[key]))
        adjusted[key] = previous
    return adjusted


def _intervals(matrix):
    """Joint resampling over sorted layouts, keeping all four contrasts paired."""
    n = len(matrix)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty((BOOTSTRAPS, matrix.shape[1]), dtype=np.float64)
    chunk = max(1, 250_000//n)
    for start in range(0, BOOTSTRAPS, chunk):
        batch = min(chunk, BOOTSTRAPS-start)
        ix = rng.integers(0, n, size=(batch, n))
        estimates[start:start+batch] = matrix[ix].sum(axis=1, dtype=np.int64) / (len(TRAINING_SEEDS)*n)
    return np.quantile(estimates, [.025, .975], axis=0, method="linear").T.tolist()


def _counts(changes):
    return dict(wins=int(np.count_nonzero(changes > 0)),
                losses=int(np.count_nonzero(changes < 0)),
                ties=int(np.count_nonzero(changes == 0)))


def analyze(rows, field="passed"):
    """Return JSON-ready rates, paired differences and four Holm-adjusted tests.

    Boolean field values are required. Unknown values or missing cells must
    be resolved or declared separately before analysis. No implicit filtering.
    Rates, differences and interval endpoints are fractions, not percentages.
    """
    seeds, arrays = _panel(rows, field)
    n = len(seeds)
    groups = {}
    for name, sds in REPLICATES.items():
        matrix = arrays[name]
        groups[name] = dict(
            by_seed={str(sd): dict(successes=int(col.sum()), n=n, rate=int(col.sum())/n)
                     for sd, col in zip(sds, matrix.T)},
            mean_successes=int(matrix.sum())/len(sds),
            mean_rate=int(matrix.sum())/(n*len(sds)),
            runs=int(matrix.size))
    full = arrays["Full"]
    paired, p = {}, {}
    contrasts = []
    for other in BASELINES:
        # Geo stays [N,1] in its own group. Broadcasting here only aligns pairs.
        comparator = np.broadcast_to(arrays[other], full.shape)
        changes = full-comparator
        hits = changes.sum(axis=1)
        contrasts.append(hits)
        p[other] = _exact(hits)
        by_seed = {}
        for j, sd in enumerate(TRAINING_SEEDS):
            col = changes[:,j]
            by_seed[str(sd)] = dict(**_counts(col), n=n, delta=int(col.sum())/n,
                                    full_successes=int(full[:,j].sum()),
                                    other_successes=int(comparator[:,j].sum()),
                                    other_sd=0 if other == "Geo" else sd)
        layouts = []
        for i, seed in enumerate(seeds):
            signs = _counts(changes[i])
            mixed = bool(signs["wins"] and signs["losses"])
            layouts.append(dict(seed=seed, full_hits=int(full[i].sum()),
                                other_hits=int(comparator[i].sum()), delta_hits=int(hits[i]),
                                delta=int(hits[i])/len(TRAINING_SEEDS),
                                changes={str(sd): int(x) for sd,x in zip(TRAINING_SEEDS,changes[i])},
                                seed_wins=signs["wins"], seed_losses=signs["losses"],
                                seed_ties=signs["ties"], mixed_sign=mixed))
        paired[other] = dict(**_counts(hits), n=n, by_seed=by_seed, layouts=layouts,
                             delta=int(hits.sum())/(n*len(TRAINING_SEEDS)), p_exact=p[other],
                             mixed_sign_layouts=sum(row["mixed_sign"] for row in layouts),
                             tied_with_changes=sum(row["mixed_sign"] and row["delta_hits"]==0 for row in layouts))
    adjusted = _holm(p)
    for name, interval in zip(BASELINES, _intervals(np.column_stack(contrasts))):
        paired[name].update(p_holm=adjusted[name], ci95=interval)
    method = dict(unit="layout", primary="Full minus comparator, averaged over fixed training seeds",
                  training_seeds=list(TRAINING_SEEDS), geometry_seed=0, cells_per_layout=len(CELLS),
                  geo="one measured result per layout, expanded only for seed-aligned differences",
                  test="two-sided exact layout sign flips on integer hit differences, ties included",
                  adjustment="Holm across four primary contrasts for this outcome",
                  bootstrap="paired layout percentile 95% CI, unadjusted",
                  bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED)
    return dict(field=field, n_layouts=n, groups=groups, paired=paired, method=method)
