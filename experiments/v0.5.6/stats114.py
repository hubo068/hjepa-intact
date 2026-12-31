"""Root-paired trials of learned relative actions and reduced references.

Each contrast is left minus right, on the full preassigned grid. Near is the
rate of episodes with a measured TCP gap strictly below 105 mm. A negative
near delta is favorable, so near wins count reductions. Whole-task success
and near incidents have separate Holm families. Red pickup is descriptive.
"""
from itertools import product
from math import isclose
from statistics import variance

import numpy as np

from cross99 import _votes, _exact as count_tails
from stats82 import _counts, _effect, _holm, _integer, _unique, BOOTSTRAPS, RNG_SEED
from stats94 import _ops, _require
from stats96 import _finite, _red_summary
from stats104 import _boot, _checked, OUTCOMES as PRIOR_OUTCOMES
from stats109 import _physical


SEEDS = (3072, 3073)
DEVGROUPS = ("C101", "G6", "G6Half", "G6Zero", "T12", "N12", "R12", "D12", "D25", "N0", "R0", "D0")
MAIN = ("C101", "G6", "G6Half", "T12", "N12", "R12", "D12", "D0")
TESTS = ("T12-G6Half", "N12-T12", "R12-N12", "D12-R12", "D12-G6", "D0-D12", "G6-C101")
DEVTESTS = TESTS + ("D25-G6", "D12-D25", "N0-G6Zero", "R0-N0", "D0-R0")
NEARTESTS = ("D12-R12", "D12-G6Half", "D12-G6", "D0-D12")
REFERENCE = {**dict.fromkeys(("C101", "G6", "D25"), .25),
             **dict.fromkeys(("G6Half", "T12", "N12", "R12", "D12"), .125),
             **dict.fromkeys(("G6Zero", "N0", "R0", "D0"), 0.)}
OUTCOMES = (*PRIOR_OUTCOMES, "near")


def _design(layouts, groups, seeds, tests):
    roots = _unique(layouts, "layouts", numbers=True)
    seeds = _unique(seeds, "training seeds", numbers=True)
    groups = _unique(groups, "groups")
    tests = _unique(tests, "contrasts")
    _require(tuple(seeds) == SEEDS, "unexpected training seed")
    if set(groups) == set(DEVGROUPS):
        _require(len(roots) == 10 and set(tests) == set(DEVTESTS), "developer panel")
        family = "exploratory_holm_12"
    else:
        _require(len(roots) == 20 and set(groups) == set(MAIN) and set(tests) == set(TESTS),
                 "main panel")
        family = "primary_holm_7"
    return roots, groups, seeds, tests, family


def _near(row):
    # auditbase62 reports number of near samples in all 590 steps.
    n, gap = row["near"], row["min_mm"]
    _require(_integer(n) and n <= 590 and _finite(gap) and gap >= 0 and
             (n > 0) == (gap < 105.), "invalid near count or closest approach")
    return int(n > 0)


def _coefficient(batch):
    value = batch.get("reference_coefficient")
    _require(_finite(value) and value == REFERENCE[batch["rows"][0]["group"]],
             "deployed reference coefficient")


def analyze(records, layouts, groups, seeds, tests):
    roots, groups, seeds, tests, family = _design(layouts, groups, seeds, tests)
    batches, bank, grid, _ = _checked(records, roots, groups, seeds)
    for batch in records:
        _coefficient(batch)
    grid["near"] = {g: np.asarray([[_near(bank[g, r, s]) for s in seeds] for r in roots])
                    for g in groups}
    n = len(roots)
    pairs = n * len(seeds)
    boot = _boot(n)

    def counts(cols):
        return {g: {k: int(grid[k][g][:, cols].sum()) for k in OUTCOMES} for g in groups}

    def per_layout(metric):
        return {str(r): {g: int(grid[metric][g][i].sum()) for g in groups}
                for i, r in enumerate(roots)}

    totals = counts(slice(None))
    rates = {g: {k: v/pairs for k, v in row.items()} for g, row in totals.items()}
    by_training = {str(s): dict(counts=counts(j), event={}, pickup={}, near={})
                   for j, s in enumerate(seeds)}
    contrasts = {"event": {}, "pickup": {}, "near": {}}
    for metric, comparisons in contrasts.items():
        for name in (NEARTESTS if metric == "near" else tests):
            a, b = name.split("-")
            diff = grid[metric][a] - grid[metric][b]
            item = _effect(diff, roots, boot, metric != "pickup")
            if metric == "near":
                # Only the vote labels reverse. Estimates remain risk differences.
                item.update(_counts(-diff.sum(1)), votes=_counts(-diff))
            comparisons[name] = item
            for j, s in enumerate(seeds):
                d = diff[:, j]
                by_training[str(s)][metric][name] = dict(
                    delta=float(d.mean()), **_counts(-d if metric == "near" else d))
    _holm(contrasts["event"])
    _holm(contrasts["near"])
    red = {g: _red_summary([bank[g, r, s]["red"] for r in roots for s in seeds])
           for g in groups}
    ops = {g: _ops(g, batches[g]) for g in groups}
    for g in groups:
        del ops[g]["reference"]
        ops[g].update(red=red[g], reference_fraction=REFERENCE[g])
        _require(ops[g]["near_episodes"] == totals[g]["near"], "inconsistent near count")
    return dict(layouts=n, seeds=roots, training=seeds, pairs=pairs, episodes=len(bank),
                counts=totals, groups=rates, tests=contrasts["event"], pickup_tests=contrasts["pickup"],
                primary="event", family=family, interaction={}, factors={}, red=red, ops=ops,
                near_tests=contrasts["near"], near_family="near_holm_4", near_lower_is_better=True,
                by_training=by_training, by_layout=per_layout("event"), near_by_layout=per_layout("near"),
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))


def _independent(cells, roots, tests, metric, draws, by_training):
    """Recompute root signs by combinatorial counting, CIs by bootstrap multiplicities."""
    def signs(values):
        return _votes([-v for v in values] if metric == "near" else values)

    out = {}
    for name in tests:
        a, b = name.split("-")
        votes = [cells[a, r, s][metric] - cells[b, r, s][metric] for r in roots for s in SEEDS]
        net = [x+y for x, y in zip(votes[::2], votes[1::2])]
        for j, s in enumerate(SEEDS):
            v = votes[j::2]
            _require(by_training[str(s)][metric][name] == dict(delta=sum(v)/len(v), **signs(v)),
                     "per-seed contrast " + name)
        samples = np.sort(draws @ net) / len(votes)
        ci = np.interp(np.array([.025, .975])*(len(samples)-1), np.arange(len(samples)), samples)
        out[name] = dict(delta=sum(votes)/len(votes), votes=signs(votes), **signs(net),
                         changed=[r for r, d in zip(roots, net) if d], ci=ci.tolist(),
                         variance=variance(net)/4)
        if metric != "pickup":
            out[name].update(p=count_tails(net), method="exact")
    if metric != "pickup":
        ps = [v["p"] for v in out.values()]
        for v in out.values():
            v["holm"] = min(1., max(p*sum(q >= p for q in ps) for p in ps if p <= v["p"]))
    return out


def verify(records, stats, layouts, groups, seeds, tests):
    """Verify physical scores, paired effects, safety and denominators separately."""
    roots, groups, seeds, tests, family = _design(layouts, groups, seeds, tests)
    n, pairs = len(roots), len(roots)*2
    result = dict(episodes=pairs*len(groups), layouts=n, pairs=pairs, primary="event",
                  family=family, seeds=roots, training=seeds, near_family="near_holm_4",
                  near_lower_is_better=True,
                  bootstrap=dict(seed=650617, draws=20000, level=.95, unit="layout"))
    _require(all(stats[k] == v for k, v in result.items()), "assignment or denominator drift")
    cells, jobs, panels = {}, set(), {}
    for batch in records:
        rows = batch["rows"]
        _require(batch["job"] not in jobs and len(rows) == 10, "duplicate or incomplete job")
        _coefficient(batch)
        jobs.add(batch["job"])
        order = tuple(r["seed"] for r in rows)
        signature = (order, batch["source"]["restore.json"])
        _require(panels.setdefault(frozenset(order), signature) == signature and len(panels) <= n//10,
                 "inconsistent prefix panel")
        _require(batch["use"] == "one" and batch["selected"] == [1140, 0], "packet prefix")
        for row in rows:
            g, s = row["group"], row["training"]
            key = (g, row["seed"], s)
            _require(key not in cells and (g, s) == (rows[0]["group"], rows[0]["training"]),
                     "duplicate cell or mixed job")
            _require(row["total"] == 7980 and row["task_edits"] == 0, "action authority")
            near = int(row["min_mm"] < 105.)
            _require(near == _near(row), "near discrepancy")
            cells[key] = dict(_physical(row), near=near)
    _require(set(cells) == set(product(groups, roots, seeds)), "incorrect rollout grid")
    totals = {}
    for g in groups:
        totals[g] = {}
        for s in seeds:
            counts = {m: sum(cells[g, r, s][m] for r in roots) for m in OUTCOMES}
            _require(stats["by_training"][str(s)]["counts"][g] == counts, "per-seed counts")
            for k, v in counts.items():
                totals[g][k] = totals[g].get(k, 0) + v
        op = stats["ops"][g]
        _require(op["n"] == op["red"]["n"] == stats["red"][g]["n"] == pairs and
                 op["reference_fraction"] == REFERENCE[g] and op["total"] == pairs*7980
                 and op["task_edits"] == 0 and op["fifth_total"] == pairs*1596,
                 "operational denominator")
        rows = [r for b in records for r in b["rows"] if r["group"] == g]
        _require(op["near_episodes"] == totals[g]["near"] and
                 op["min_mm"] == min(r["min_mm"] for r in rows), "near summary")
        for c in ("red", "yellow", "green"):
            for k in ("pickup", "transport", "event", "passed", "empty", "dip", "slip", "separated"):
                _require(op["colors"][c][k] == sum(r["pieces"][c][k] for r in rows), c+" "+k)
        for k in ("edits", "edit_fifth", "edit_steps", "strict", "home"):
            _require(op[k] == sum(r[k] for r in rows), "control counts "+k)
    _require(stats["counts"] == totals, "group counts")
    _require(stats["groups"] == {g: {k: x/pairs for k, x in v.items()} for g, v in totals.items()},
             "group rates")
    for metric, key in (("event", "by_layout"), ("near", "near_by_layout")):
        _require(stats[key] == {
            str(r): {g: sum(cells[g, r, s][metric] for s in seeds) for g in groups} for r in roots
        }, "layout counts " + key)
    draws = np.random.default_rng(650617).integers(n, size=(20000, n))
    weights = np.stack([(draws == i).sum(axis=1) for i in range(n)], axis=1)
    for metric, target in (("event", "tests"), ("pickup", "pickup_tests"), ("near", "near_tests")):
        family_names = NEARTESTS if metric == "near" else tests
        check = _independent(cells, roots, family_names, metric, weights, stats["by_training"])
        _require(set(stats[target]) == set(check), "wrong family")
        for name, expected in check.items():
            actual = stats[target][name]
            _require(set(actual) == set(expected), "missing or extra test field")
            for key, value in expected.items():
                if key == "ci":
                    valid = np.shape(actual[key]) == (2,) and np.allclose(actual[key], value, atol=1e-12, rtol=0)
                elif key == "variance":
                    valid = isclose(actual[key], value, abs_tol=1e-12, rel_tol=0)
                else:
                    valid = actual[key] == value
                _require(valid, f"{target} {name} {key}")
        result[target] = check
    result["counts"] = totals
    return result
