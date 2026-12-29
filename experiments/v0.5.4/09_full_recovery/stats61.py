"""Nine policy rows per layout. Recovery seeds repeat a layout, not the sample size.

Each learned policy is averaged over three training seeds within the layout.
Test the absolute mean paired difference by flipping one sign per layout.
"""
from numbers import Integral
import numpy as np


SEEDS = (6101, 6102, 6103)
BASELINES = ("continue", "regrab", "view")
LEARNED = ("obs", "intact")
METHODS = BASELINES + tuple(f"{m}_{s}" for m in LEARNED for s in SEEDS)
PRIMARY = ("obs", "view", "continue")
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 610539


def _panel(rows, field):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of records")
    if not isinstance(field, str) or not field or field in ("seed", "method"):
        raise ValueError("Expected a distinct outcome field")
    panel = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not {"seed", "method", field} <= row.keys():
            raise ValueError(f"Missing fields at row {i}")
        seed, method, y = row["seed"], row["method"], row[field]
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError(f"Invalid layout at row {i}")
        if not isinstance(method, str) or method not in METHODS or type(y) is not bool:
            raise ValueError(f"Invalid method or nonboolean outcome at row {i}")
        layout = panel.setdefault(int(seed), {})
        if method in layout:
            raise ValueError(f"Duplicate {method} on layout {seed}")
        layout[method] = y
    for seed, layout in panel.items():
        if len(layout) != len(METHODS):
            raise ValueError(f"Missing {sorted(set(METHODS)-layout.keys())} on layout {seed}")
    return {m: np.array([panel[s][m] for s in sorted(panel)], dtype=np.int8) for m in METHODS}


def _exact(diff):
    """Two-sided sign randomization of the sum, in integer thirds of a win.

    Enumerate subset sums of nonzero absolute differences with integer DP.
    A subset of magnitude k assigned negative signs gives signed sum total-2k.
    The null retains magnitudes, including differences of 1/3 and 2/3.
    """
    threshold = abs(int(diff.sum()))
    if threshold == 0:
        return 1.
    weights = [abs(int(v)) for v in diff if v]
    total = sum(weights)
    ways = [1] + [0]*total
    high = 0
    for weight in weights:
        high += weight
        for k in range(high, weight-1, -1):
            ways[k] += ways[k-weight]
    extreme = sum(n for k,n in enumerate(ways) if abs(total-2*k) >= threshold)
    return extreme/(1 << len(weights))


def _counts(d, scale=1):
    return dict(wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                delta=int(d.sum())/(scale*len(d)))


def analyze(rows, field="passed"):
    """JSON-native paired rates, differences and unadjusted percentile CIs.

    The caller specifies a complete layout set. Holm adjusts the three
    primary sign-flip tests together. Regrab and per-seed changes are
    descriptive only. Lack of significance does not establish equivalence.
    """
    panel = _panel(rows, field)
    n = len(panel["continue"])
    k = len(SEEDS)
    groups = {m:int(y.sum()) for m,y in panel.items()}
    # Compare integer sums to avoid rounding ties or tail boundaries.
    units = {m:k*panel[m] for m in BASELINES}
    units.update({m:sum(panel[f"{m}_{s}"] for s in SEEDS) for m in LEARNED})
    means = {m:int(units[m].sum())/k for m in LEARNED}
    rates = {m:v/n for m,v in {**groups, **means}.items()}
    idx = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAPS,n))

    def compare(m):
        d = units["intact"]-units[m]
        seed_rows = {}
        for s in SEEDS:
            ref = f"{m}_{s}" if m in LEARNED else m
            seed_rows[str(s)] = _counts(panel[f"intact_{s}"]-panel[ref])
        ci = np.quantile(d[idx].sum(1)/(k*n), [.025,.975]).tolist()
        row = dict(**_counts(d,k), ci95=ci, by_seed=seed_rows,
                   delta_thirds={str(j):int((d == j).sum()) for j in range(-k,k+1)})
        if m in PRIMARY:
            row["p_exact"] = _exact(d)
        return row

    paired = {m:compare(m) for m in PRIMARY}
    adjusted = 0.
    for i, r in enumerate(sorted(paired.values(), key=lambda x:x["p_exact"])):
        adjusted = max(adjusted, min(1., (len(PRIMARY)-i)*r["p_exact"]))
        r["p_holm"] = adjusted
    return dict(n=n, groups=groups, means=means, rates=rates, paired=paired,
                descriptive={"regrab":compare("regrab")}, bootstrap_seed=BOOTSTRAP_SEED,
                bootstraps=BOOTSTRAPS)
