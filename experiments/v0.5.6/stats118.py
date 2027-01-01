"""Round VII. Root-paired feedback, reduced reference, clock and dynamics tests.

Both trained seeds are repeated measures of each layout, including zero
scores. Each root receives a single sign in the exact paired tests and one
multiplicity per bootstrap draw. The whole-task and near-event Holm families
are separate. The dynamical interaction and red pickup are descriptive.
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
MAIN = ("C101", "G6", "T12", "R12", "Bias", "Clean", "Direct", "Robust",
        "Small", "Zero", "Clock", "BC", "I00", "I10", "I01", "I11")
DEVGROUPS = ("Bias", "Clean", "Direct", "Robust", "Small", "Zero", "Clock", "BC", "I00", "I11")
TESTS = ("R12-Bias", "R12-Clean", "R12-Direct", "Robust-R12",
         "Small-Robust", "Zero-Small", "Clock-Zero", "I11-BC", "I11-I00",
         "I11-I01", "I11-I10", "I00-BC")
DEVTESTS = ("Small-Robust", "Zero-Small", "Clock-Zero", "I11-BC", "I11-I00", "I00-BC")
NEARTESTS = ("Robust-R12", "Small-Robust", "Zero-Small", "Clock-Zero")
DEVNEARTESTS = ("Small-Robust", "Zero-Small", "Clock-Zero")
REFERENCE = {**dict.fromkeys(MAIN, .125), "C101": .25, "G6": .25, "Small": .0625,
             "Zero": 0., "Clock": 0.}
OUTCOMES = (*PRIOR_OUTCOMES, "near")


def near_tests(groups):
    names = set(groups)
    _require(names in (set(MAIN), set(DEVGROUPS)), "unexpected design")
    return DEVNEARTESTS if names == set(DEVGROUPS) else NEARTESTS


def _design(layouts, groups, seeds, tests):
    roots = _unique(layouts, "layouts", numbers=True)
    seeds = _unique(seeds, "training seeds", numbers=True)
    groups = _unique(groups, "groups")
    tests = _unique(tests, "contrasts")
    _require(tuple(seeds) == SEEDS, "unexpected training seed")
    if set(groups) == set(DEVGROUPS):
        _require(len(roots) == 10 and set(tests) == set(DEVTESTS), "developer panel")
        family = "exploratory_holm_6"
    else:
        # The run manifest fixes the exact layout list before seeing scores.
        _require(len(roots) in (10, 20, 30) and set(groups) == set(MAIN) and set(tests) == set(TESTS),
                 "main panel")
        family = "primary_holm_12"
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
        for name in (near_tests(groups) if metric == "near" else tests):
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
    interaction = {}
    if set(groups) == set(MAIN):
        y = grid["event"]
        diff = y["I11"] - y["I10"] - y["I01"] + y["I00"]
        interaction["event"] = _effect(diff, roots, boot, False)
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
                primary="event", family=family, interaction=interaction, factors={}, red=red, ops=ops,
                near_tests=contrasts["near"], near_family=f"near_holm_{len(near_tests(groups))}", near_lower_is_better=True,
                by_training=by_training, by_layout=per_layout("event"), near_by_layout=per_layout("near"),
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))


def _recount(votes, roots, draws, metric):
    """Recount each contrast via aggregated layout votes and bootstrap multiplicities."""
    net = [x+y for x, y in zip(votes[::2], votes[1::2])]
    samples = np.sort(draws @ net) / len(votes)
    ci = np.interp(np.array([.025, .975])*(len(samples)-1), np.arange(len(samples)), samples)
    sign = -1 if metric == "near" else 1
    out = dict(delta=sum(votes)/len(votes), votes=_votes([sign*x for x in votes]),
               **_votes([sign*x for x in net]), changed=[r for r, d in zip(roots, net) if d],
               ci=ci.tolist(), variance=variance(net)/4)
    if metric in ("event", "near"):
        # Two binary outcomes per root ensure only magnitudes 0, 1, 2.
        _require(all(abs(x) <= 2 for x in net), "invalid paired count")
        out.update(p=count_tails(net), method="exact")
    return out


def _independent(cells, roots, tests, metric, draws, by_training):
    """Reconstruct policy differences, using combinatorial counts for exact p-values."""
    out = {}
    for name in tests:
        a, b = name.split("-")
        votes = [cells[a, r, s][metric] - cells[b, r, s][metric] for r in roots for s in SEEDS]
        for j, s in enumerate(SEEDS):
            v = votes[j::2]
            signs = _votes([-x for x in v] if metric == "near" else v)
            _require(by_training[str(s)][metric][name] == dict(delta=sum(v)/len(v), **signs),
                     "per-seed contrast " + name)
        out[name] = _recount(votes, roots, draws, metric)
    if metric != "pickup":
        ps = [v["p"] for v in out.values()]
        for v in out.values():
            v["holm"] = min(1., max(p*sum(q >= p for q in ps) for p in ps if p <= v["p"]))
    return out


def _compare(actual, expected, name):
    _require(set(actual) == set(expected), "missing or extra test field")
    for key, value in expected.items():
        if key == "ci":
            valid = np.shape(actual[key]) == (2,) and np.allclose(actual[key], value, atol=1e-12, rtol=0)
        elif key == "variance":
            valid = isclose(actual[key], value, abs_tol=1e-12, rel_tol=0)
        else:
            valid = actual[key] == value
        _require(valid, f"{name} {key}")


def verify(records, stats, layouts, groups, seeds, tests):
    """Verify physical scores, paired effects, safety and denominators separately."""
    roots, groups, seeds, tests, family = _design(layouts, groups, seeds, tests)
    n, pairs = len(roots), len(roots)*2
    result = dict(episodes=pairs*len(groups), layouts=n, pairs=pairs, primary="event",
                  family=family, seeds=roots, training=seeds, near_family=f"near_holm_{len(near_tests(groups))}",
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
        red = _red_summary([r["red"] for r in rows])
        _require(red == op["red"] == stats["red"][g], "red summary")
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
        family_names = near_tests(groups) if metric == "near" else tests
        check = _independent(cells, roots, family_names, metric, weights, stats["by_training"])
        _require(set(stats[target]) == set(check), "wrong family")
        for name, expected in check.items():
            _compare(stats[target][name], expected, name)
        result[target] = check
    if set(groups) == set(MAIN):
        # Difference of two within-layout Forward gains, conditional on inverse loss.
        def gain(root, seed, inverse):
            return (cells["I1"+inverse, root, seed]["event"]
                    - cells["I0"+inverse, root, seed]["event"])

        values = [gain(r, s, "1")-gain(r, s, "0") for r in roots for s in SEEDS]
        extra = _recount(values, roots, weights, "interaction")
        _require(set(stats["interaction"]) == {"event"}, "interaction metrics")
        _compare(stats["interaction"]["event"], extra, "interaction")
        result["interaction"] = {"event": extra}
    else:
        _require(stats["interaction"] == {}, "no factorial panel in development")
        result["interaction"] = {}
    result["counts"] = totals
    return result
