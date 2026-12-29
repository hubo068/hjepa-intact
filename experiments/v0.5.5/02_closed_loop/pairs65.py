"""Layout-paired Isaac Sim scores. The confirmatory family is bridge only.

Pass a list of episode dictionaries and ordered (group, reference) contrasts
to analyze(). All rates and differences are fractions. Resampling holds the
fitted models and the assigned training seeds fixed. A layout always counts
once, even if the numbers of training seeds differ across layouts.
"""
from collections.abc import Mapping
import numpy as np

METRICS = ("bridge", "event", "strict", "passed", "native", "home")
BOOTSTRAPS = 20_000
SIGN_DRAWS = 100_000
RNG_SEED = 650617


def _panel(rows):
    """Order and validate keys before calculating any between-group means."""
    groups = {}
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i}: expected an episode dictionary")
        g = row.get("group")
        if not isinstance(g, str) or not g.strip():
            raise ValueError(f"row {i}: invalid group")
        for field in ("seed", "training"):
            v = row.get(field)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"row {i}: expected integer {field}")
        key = int(row["seed"]), int(row["training"])
        group = groups.setdefault(g, {})
        if key in group:
            raise ValueError(f"duplicate layout/training pair {g} {key}")
        for field in METRICS:
            if not isinstance(row.get(field), (bool, np.bool_)):
                raise ValueError(f"row {i}: expected boolean {field}")
        group[key] = [int(row[field]) for field in METRICS]
    if not groups:
        raise ValueError("empty panel")
    keys = sorted(next(iter(groups.values())))
    x = {}
    for g in sorted(groups):
        if sorted(groups[g]) != keys:
            raise ValueError(f"unpaired layout/training keys in {g}")
        x[g] = np.array([groups[g][key] for key in keys], dtype=np.int64)
    return keys, x


def _sign_test(delta):
    """Two-sided test of the paired mean. Tied layouts have no effect on flips."""
    x = delta[delta != 0]
    threshold = abs(x.sum()) - 1.e-12 * max(1, len(x))
    if len(x) <= 20:
        sums = np.zeros(1)
        for v in x:
            sums = np.concatenate((sums+v, sums-v))
        return float(np.mean(np.abs(sums) >= threshold)), "exact"
    rng = np.random.default_rng(RNG_SEED+1)
    hits = 0
    for i in range(0, SIGN_DRAWS, 1000):
        n = min(SIGN_DRAWS-i, 1000)
        signs = 2*rng.integers(2, size=(n,len(x)), dtype=np.int8) - 1
        hits += int(np.count_nonzero(np.abs((signs*x).sum(1)) >= threshold))
    return (hits+1)/(SIGN_DRAWS+1), "monte_carlo"


def _counts(x):
    return dict(wins=int((x > 0).sum()), losses=int((x < 0).sum()), ties=int((x == 0).sum()))


def _summary(delta, seeds, resamples):
    sample = delta[resamples].mean(axis=1)
    return dict(delta=float(delta.mean()), ci=np.quantile(sample,[.025,.975]).tolist(),
                changed=[s for s,d in zip(seeds,delta) if d != 0], **_counts(delta))


def analyze(rows, contrasts):
    """Compare paired closed-loop groups, retaining zero differences and failures.

    wins/losses/ties refer to the sign of the layout mean difference. Under
    votes they count individual (layout, training seed) pairs. Interactions
    and non-bridge metrics are descriptive and do not expand the Holm family.
    """
    keys, raw = _panel(rows)
    seeds, starts, ns = np.unique([s for s,t in keys], return_index=True, return_counts=True)
    seeds = seeds.tolist()
    # Use sums before subtracting so exactly tied layout votes stay tied.
    sums = {g: np.add.reduceat(a,starts,axis=0) for g,a in raw.items()}
    rates = {g: dict(zip(METRICS,(a/ns[:,None]).mean(0).tolist())) for g,a in sums.items()}
    counts = {g: dict(zip(METRICS,a.sum(0).tolist())) for g,a in raw.items()}
    rng = np.random.default_rng(RNG_SEED)
    boot = rng.integers(len(seeds),size=(BOOTSTRAPS,len(seeds)))
    tests = {}
    descriptive = {m:{} for m in METRICS[1:]}
    for contrast in contrasts:
        if not isinstance(contrast,(list,tuple)) or len(contrast) != 2:
            raise ValueError(f"expected (group, reference), got {contrast!r}")
        g, ref = contrast
        label = f"{g}-{ref}"
        if g not in raw or ref not in raw or g == ref or label in tests:
            raise ValueError(f"invalid or duplicate contrast {label}")
        delta = (sums[g]-sums[ref])/ns[:,None]
        votes = raw[g]-raw[ref]
        for i, m in enumerate(METRICS):
            summary = _summary(delta[:,i],seeds,boot)
            summary["votes"] = _counts(votes[:,i])
            if m == "bridge":
                p, method = _sign_test(delta[:,i])
                tests[label] = dict(summary, p=p, method=method)
            else:
                descriptive[m][label] = summary
    adjusted = 0.
    for i, result in enumerate(sorted(tests.values(),key=lambda t:t["p"])):
        adjusted = max(adjusted,min(1.,(len(tests)-i)*result["p"]))
        result["holm"] = adjusted
    out = dict(layouts=len(seeds), seeds=seeds, pairs=len(keys), keys=[list(k) for k in keys],
               groups=rates, counts=counts, tests=tests, descriptive=descriptive, primary="bridge",
               bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))
    if {"I00","I10","I01","I11"}.issubset(sums):
        value = sums["I11"]-sums["I10"]-sums["I01"]+sums["I00"]
        out["interaction"] = _summary(value[:,0]/ns,seeds,boot)
    return out
