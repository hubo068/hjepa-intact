"""Two frozen layout-paired families for the goal and reference studies.

The four developer comparisons are exploratory. On fresh layouts the last
three groups use the same G6 weights. Each root, with both seeds intact,
is the unit for bootstrap resampling and exact sign swaps.
"""
from itertools import product
from math import isclose
from statistics import variance

import numpy as np

from cross99 import _score, _votes, _exact as count_tails
from stats82 import _counts, _effect, _holm, _unique, BOOTSTRAPS, RNG_SEED
from stats94 import _ops, _require
from stats96 import _red_summary
from stats104 import _boot, _checked, OUTCOMES


SEEDS = (3072, 3073)
DEVGROUPS = ("C101", "G3", "G4", "G5", "G6")
DEVTESTS = ("G3-C101", "G4-G3", "G5-G4", "G6-G5")
MAIN = ("C101", "G6", "G6Half", "G6Zero")
TESTS = ("G6-C101", "G6Half-G6", "G6Zero-G6Half", "G6Zero-G6")
REFERENCE = {**dict.fromkeys(DEVGROUPS, .25), "G6Half": .125, "G6Zero": 0.}


def _design(layouts, groups, seeds, tests):
    roots = _unique(layouts, "layouts", numbers=True)
    seeds = _unique(seeds, "training seeds", numbers=True)
    groups = _unique(groups, "groups")
    tests = _unique(tests, "contrasts")
    _require(tuple(seeds) == SEEDS, "unexpected training seed")
    if set(groups) == set(DEVGROUPS):
        _require(len(roots) == 10 and set(tests) == set(DEVTESTS), "developer panel")
        family = "exploratory_holm_4"
    else:
        _require(len(roots) == 20 and set(groups) == set(MAIN) and set(tests) == set(TESTS),
                 "main panel")
        family = "primary_holm_4"
    return roots, groups, seeds, tests, family


def analyze(records, layouts, groups, seeds, tests):
    """Compute all predeclared comparisons. 'pickup' refers to the red block."""
    roots, groups, seeds, tests, family = _design(layouts, groups, seeds, tests)
    batches, bank, grid, _ = _checked(records, roots, groups, seeds)
    n = len(roots)
    pairs = n * len(seeds)
    boot = _boot(n)

    def counts(cols):
        return {g: {k: int(grid[k][g][:, cols].sum()) for k in OUTCOMES} for g in groups}

    totals = counts(slice(None))
    rates = {g: {k: v/pairs for k, v in row.items()} for g, row in totals.items()}
    by_training = {str(s): dict(counts=counts(j), event={}, pickup={}) for j, s in enumerate(seeds)}
    by_layout = {str(r): {g: int(grid["event"][g][i].sum()) for g in groups}
                 for i, r in enumerate(roots)}
    contrasts = {"event": {}, "pickup": {}}
    for metric, comparisons in contrasts.items():
        for name in tests:
            a, b = name.split("-")
            diff = grid[metric][a] - grid[metric][b]
            comparisons[name] = _effect(diff, roots, boot, metric == "event")
            for j, s in enumerate(seeds):
                d = diff[:, j]
                by_training[str(s)][metric][name] = dict(delta=float(d.mean()), **_counts(d))
    _holm(contrasts["event"])
    red = {g: _red_summary([bank[g, r, s]["red"] for r in roots for s in seeds])
           for g in groups}
    ops = {g: _ops(g, batches[g]) for g in groups}
    for g in groups:
        # Remove the old campaign's constant label. This fraction describes
        # the planned fitted contribution, not a measured action override rate.
        del ops[g]["reference"]
        ops[g].update(red=red[g], reference_fraction=REFERENCE[g])
    return dict(layouts=n, seeds=roots, training=seeds, pairs=pairs, episodes=len(bank),
                counts=totals, groups=rates, tests=contrasts["event"], pickup_tests=contrasts["pickup"],
                primary="event", family=family, interaction={}, factors={}, red=red, ops=ops,
                by_training=by_training, by_layout=by_layout,
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))


def _physical(row):
    """Reconstruct full event and bridge from the physical evidence fields."""
    event, pickup = _score(row)
    pieces = row["pieces"]
    for c, label in zip(("red", "yellow", "green"), row["targets"], strict=True):
        p = pieces[c]
        _require(p["target"] is label and p["evidence"] is (label and p["pickup"] and p["transport"]),
                 "piece evidence "+c)
    strict = row["passed"] and all(p["evidence"] for p in pieces.values())
    bridge = strict and all(p["bridge"] for p in pieces.values())
    _require(row["strict"] is strict and row["bridge"] is bridge, "bridge evidence")
    return dict(bridge=int(bridge), event=event, passed=int(row["passed"]), native=int(row["native"]),
                pickup=pickup, green_pickup=int(pieces["green"]["pickup"]),
                yellow_target=int(pieces["yellow"]["target"]), red_slip=int(pieces["red"]["slip"]))


def _independent(cells, roots, tests, metric, draws, by_training):
    """Cross-check signs by combinatorial tail counting and bootstrap by root multiplicities."""
    out = {}
    for name in tests:
        a, b = name.split("-")
        votes = [cells[a, r, s][metric] - cells[b, r, s][metric] for r in roots for s in SEEDS]
        net = [x+y for x, y in zip(votes[::2], votes[1::2])]
        for j, s in enumerate(SEEDS):
            v = votes[j::2]
            _require(by_training[str(s)][metric][name] == dict(delta=sum(v)/len(v), **_votes(v)),
                     "per-seed contrast " + name)
        samples = np.sort(draws @ net) / len(votes)
        ci = np.interp(np.array([.025, .975])*(len(samples)-1), np.arange(len(samples)), samples)
        out[name] = dict(delta=sum(votes)/len(votes), votes=_votes(votes), **_votes(net),
                         changed=[r for r, d in zip(roots, net) if d], ci=ci.tolist(),
                         variance=variance(net)/4)
        if metric == "event":
            out[name].update(p=count_tails(net), method="exact")
    if metric == "event":
        ps = [v["p"] for v in out.values()]
        for v in out.values():
            v["holm"] = min(1., max(p*sum(q >= p for q in ps) for p in ps if p <= v["p"]))
    return out


def verify(records, stats, layouts, groups, seeds, tests):
    """Validate physical rows and reported tests independently of analyze().

    Plan hashes, loaded checkpoint identity, and the fallback vision trace
    must additionally be checked by the enclosing protocol.
    """
    roots, groups, seeds, tests, family = _design(layouts, groups, seeds, tests)
    n, pairs = len(roots), len(roots)*2
    result = dict(episodes=pairs*len(groups), layouts=n, pairs=pairs, primary="event",
                  family=family, seeds=roots, training=seeds,
                  bootstrap=dict(seed=650617, draws=20000, level=.95, unit="layout"))
    _require(all(stats[k] == v for k, v in result.items()), "assignment or denominator drift")
    cells, jobs, panels = {}, set(), {}
    for batch in records:
        rows = batch["rows"]
        _require(batch["job"] not in jobs and len(rows) == 10, "duplicate or incomplete job")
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
            cells[key] = _physical(row)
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
                 and op["task_edits"] == 0, "operational denominator")
        rows = [r for b in records for r in b["rows"] if r["group"] == g]
        for c in ("red", "yellow", "green"):
            for k in ("pickup", "transport", "event", "passed", "empty", "dip", "slip", "separated"):
                _require(op["colors"][c][k] == sum(r["pieces"][c][k] for r in rows), c+" "+k)
        for k in ("edits", "edit_fifth", "edit_steps", "strict", "home"):
            _require(op[k] == sum(r[k] for r in rows), "control counts "+k)
    _require(stats["counts"] == totals, "group counts")
    _require(stats["groups"] == {g: {k: x/pairs for k, x in v.items()} for g, v in totals.items()},
             "group success rates")
    _require(stats["by_layout"] == {
        str(r): {g: sum(cells[g, r, s]["event"] for s in seeds) for g in groups} for r in roots
    }, "layout counts")
    draws = np.random.default_rng(650617).integers(n, size=(20000, n))
    weights = np.stack([(draws == i).sum(axis=1) for i in range(n)], axis=1)
    for metric, target in (("event", "tests"), ("pickup", "pickup_tests")):
        check = _independent(cells, roots, tests, metric, weights, stats["by_training"])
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
