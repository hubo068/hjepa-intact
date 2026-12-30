"""Layout-paired confirmation of the frozen Fwd comparisons.

Input follows audit66. Every planned (layout, trained seed, policy) is
required exactly once. The five fitted models are repeated measures, so
resampling and label swaps operate on whole root layouts. Effects are
fractions. Intervals are marginal percentile intervals. Only bridge is
confirmatory. The physical event score has a separate secondary family.
"""
from collections.abc import Mapping
from math import ceil
from statistics import NormalDist

import numpy as np


METRICS = ("bridge", "event", "passed", "native")
BOOTSTRAPS = 20_000
RNG_SEED = 650617
PRIMARY = ("Fwd-I00", "Fwd-BC")


def _integer(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 0


def _unique(values, field, numbers=False):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"expected a sequence of {field}")
    values = list(values)
    if numbers:
        if not all(map(_integer, values)):
            raise ValueError(f"invalid {field}")
        values = sorted(map(int, values))
    elif any(not isinstance(k, str) or not k or k.strip() != k for k in values):
        raise ValueError(f"invalid {field}")
    if not values or len(set(values)) != len(values):
        raise ValueError(f"missing or duplicate {field}")
    return values


def _panel(rows, layouts, seeds, groups):
    layout_ids, train_ids, policies = set(layouts), set(seeds), set(groups)
    cells = {}
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"invalid row {i}")
        root, t, g = (row.get(k) for k in ("seed", "training", "group"))
        if not _integer(root) or root not in layout_ids:
            raise ValueError(f"unplanned layout in row {i}")
        if not _integer(t) or t not in train_ids:
            raise ValueError(f"unplanned training seed in row {i}")
        if not isinstance(g, str) or g not in policies:
            raise ValueError(f"unplanned group in row {i}")
        key = int(root), int(t), g
        if key in cells:
            raise ValueError(f"duplicate cell {key}")
        if not all(isinstance(row.get(m), (bool, np.bool_)) for m in METRICS):
            raise ValueError(f"missing or nonboolean score in row {i}")
        if (row["bridge"] or row["event"]) and not row["passed"]:
            raise ValueError(f"transfer without final placement in row {i}")
        cells[key] = [row[m] for m in METRICS]
    try:
        return {g: np.asarray([[cells[i, t, g] for t in seeds] for i in layouts],
                              dtype=np.int64) for g in groups}
    except KeyError as exc:
        raise ValueError(f"missing planned cell {exc.args[0]}") from exc


def _exact(net):
    """Two-sided sign flips of integer layout differences, including ties.

    Each subset of layouts flipped from the all-positive configuration
    subtracts twice its weight. Equal and opposite tails match exactly.
    Use Python integers for multiplicities even on panels above 64 roots.
    """
    observed = abs(sum(map(int, net)))
    if observed == 0:
        return 1.
    mass = [1]
    for n in net:
        weight = abs(int(n))
        if weight:
            padding = [0] * weight
            mass = [a+b for a, b in zip(mass + padding, padding + mass)]
    cutoff = (len(mass)-1-observed)//2
    return 2*sum(mass[:cutoff+1]) / sum(mass)


def _holm(family):
    bound = 0.
    for i, r in enumerate(sorted(family.values(), key=lambda v: v["p"])):
        bound = max(bound, min(1., (len(family)-i)*r["p"]))
        r["holm"] = bound


def _counts(d):
    return dict(wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()))


def _effect(d, layouts, boot, test):
    net = d.sum(1)
    sample = net[boot].sum(1) / d.size
    result = dict(delta=float(d.sum()) / d.size,
                  ci=np.quantile(sample, [.025, .975]).tolist(),
                  variance=float((net / d.shape[1]).var(ddof=1)),
                  votes=_counts(d), changed=[s for s, n in zip(layouts, net) if n],
                  **_counts(net))
    if test:
        result.update(method="exact", p=_exact(net))
    return result


def analyze82(rows, layouts, seeds, groups, tests):
    """Analyze the full crossed grid using the preregistered two tests.

    'seed' in a row is the layout ID and 'training' is the fit seed.
    As in stats76, top-level seeds are root IDs, training lists fit seeds,
    and votes counts individual paired rollouts. Any extra groups appear in
    the descriptive tables but cannot silently expand the testing family.
    """
    layouts = _unique(layouts, "layout", numbers=True)
    seeds = _unique(seeds, "training seed", numbers=True)
    groups = _unique(groups, "group")
    tests = _unique(tests, "test")
    if len(layouts) < 2:
        raise ValueError("at least two independent layouts required")
    if set(tests) != set(PRIMARY) or not {"Fwd", "I00", "BC"} <= set(groups):
        raise ValueError("expected Fwd-I00 and Fwd-BC as the two primary contrasts")
    raw = _panel(rows, layouts, seeds, groups)
    n = len(layouts)
    keys = [[s, t] for s in layouts for t in seeds]
    boot = np.random.default_rng(RNG_SEED).integers(n, size=(BOOTSTRAPS, n))
    totals = {g: dict(zip(METRICS, a.sum((0, 1)).tolist())) for g, a in raw.items()}
    rates = {g: {m: v/len(keys) for m, v in r.items()} for g, r in totals.items()}
    effects = {m: {} for m in METRICS}
    by_training = {}
    for j, t in enumerate(seeds):
        counts = {g: dict(zip(METRICS, a[:, j].sum(0).tolist())) for g, a in raw.items()}
        by_training[str(t)] = dict(counts=counts, bridge={}, event={})
    for name in tests:
        a, b = name.split("-")
        diff = raw[a] - raw[b]
        for i, m in enumerate(METRICS):
            tested = m in ("bridge", "event")
            effects[m][name] = _effect(diff[:, :, i], layouts, boot, tested)
            if tested:
                for j, t in enumerate(seeds):
                    d = diff[:, j, i]
                    by_training[str(t)][m][name] = dict(delta=float(d.mean()), **_counts(d))
    primary = effects.pop("bridge")
    _holm(primary)
    _holm(effects["event"])
    by_layout = {str(s): {g: int(a[i, :, 0].sum()) for g, a in raw.items()}
                 for i, s in enumerate(layouts)}
    return dict(layouts=n, seeds=layouts, training=seeds, keys=keys, pairs=len(keys),
                groups=rates, counts=totals, tests=primary, descriptive=effects,
                primary="bridge", family="primary_holm_2", secondary="event_separate_holm_2",
                by_training=by_training, by_layout=by_layout,
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))


def plan82(summary):
    """Approximate per-test power, based on a previous complete panel.

    Use sample variance across layout means and the stricter Bonferroni
    threshold for both comparisons. A zero pilot variance is uninformative.
    Costs cover the three primary groups only, excluding capture and startup.
    """
    z = NormalDist().inv_cdf(1-.05/(2*len(PRIMARY))) + NormalDist().inv_cdf(.80)
    out = {}
    for effect in (.05, .10):
        sizes = {}
        for name in PRIMARY:
            v = summary["tests"][name]["variance"]
            if not np.isfinite(v) or v <= 0:
                raise ValueError("positive pilot variance required for planning")
            sizes[name] = ceil(z**2*v/effect**2)
        roots = 10*ceil(max(sizes.values())/10)
        episodes = roots*len(summary["training"])*3
        batches = episodes//10
        out[f"{effect:.2f}"] = dict(required=sizes, layouts=roots, episodes=episodes,
                                  four_gpu_minutes=5*ceil(batches/4), gpu_hours=5*batches/60)
    return out
