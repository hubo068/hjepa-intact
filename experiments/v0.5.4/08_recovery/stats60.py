"""Six single-seed policies, one paired binary outcome per layout and policy."""
from math import comb
from numbers import Integral
import numpy as np


METHODS = ("off", "old", "fixed", "guard", "obs", "intact")
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 600539


def _exact(wins, losses):
    """Exact two-sided conditional McNemar test. Concordant pairs drop out."""
    d = wins + losses
    tail = sum(comb(d, j) for j in range(min(wins, losses)+1))
    return min(1., 2*tail/(1 << d))


def analyze(rows, field="passed"):
    """Report intact minus each baseline. Rates and CI bounds are fractions.

    Accept a complete panel of 1..40 layouts, including a prefiltered aligned
    subset. No imputation or per-comparison deletion of incomplete layouts.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of records")
    if not isinstance(field, str) or not field or field in ("seed", "method"):
        raise ValueError("Expected a distinct outcome field")
    panel = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not {"seed", "method", field} <= row.keys():
            raise ValueError(f"Missing fields at row {index}")
        seed, key, value = row["seed"], row["method"], row[field]
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError(f"Invalid layout at row {index}")
        if not isinstance(key, str) or key not in METHODS or type(value) is not bool:
            raise ValueError(f"Invalid method or nonboolean outcome at row {index}")
        layout = panel.setdefault(int(seed), {})
        if key in layout:
            raise ValueError(f"Duplicate method {key} on layout {seed}")
        layout[key] = value
    n = len(panel)
    if n > 40:
        raise ValueError("Expected at most 40 distinct layouts")
    for seed, layout in panel.items():
        if len(layout) != len(METHODS):
            raise ValueError(f"Missing {sorted(set(METHODS)-layout.keys())} on layout {seed}")
    y = np.array([[panel[s][k] for k in METHODS] for s in sorted(panel)], dtype=np.int8)
    groups = {key:int(col.sum()) for key,col in zip(METHODS,y.T)}
    changes = y[:, -1:] - y[:, :-1]
    # Resample whole layouts. All five contrasts use the very same draws.
    idx = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAPS,n))
    bounds = np.quantile(changes[idx].mean(axis=1), [.025,.975], axis=0).T
    paired = {}
    for key, col, ci in zip(METHODS[:-1],changes.T,bounds):
        wins, losses = int((col>0).sum()), int((col<0).sum())
        paired[key] = dict(wins=wins, losses=losses, ties=n-wins-losses,
                           delta=(wins-losses)/n, ci95=ci.tolist(), p_exact=_exact(wins,losses))
    previous = 0.
    for j, row in enumerate(sorted(paired.values(), key=lambda r:r["p_exact"])):
        previous = max(previous, min(1., (len(paired)-j)*row["p_exact"]))
        row["p_holm"] = previous
    return dict(n=n, groups=groups, paired=paired)
