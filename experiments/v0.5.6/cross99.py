"""Independent, read-only publication check for the 400-episode authorization.

Only the physical evidence in the exported rows and the fixed assignment
below determine the expected results. No project model, score or statistics
module is imported. This complements the A10 trace replay and hash checks.
"""
from itertools import product
from math import comb, isfinite
from random import Random


MAIN = ("Full", "DropF", "DropI", "NoneAux", "Split", "I00", "BC")
DEV = tuple(f"C{i:03b}" for i in range(8)) + MAIN[:4]
COLORS = ("red", "yellow", "green")
FIRST = ("robot", "prev", "ids", "skills", "views", "goals")


def _draw(seed, lo, hi, n):
    return Random(seed).sample(range(lo*1_000_000, hi*1_000_000), n)


# design65 (including train, excluded, dev and screen), schedule68, pilot72,
# extend89 and the first supplement. Development intentionally reuses 10.
OLD = (_draw(650612, 72, 78, 100) + _draw(681231, 81, 87, 40)
       + _draw(720512, 88, 95, 50) + _draw(560812, 96, 99, 70)
       + _draw(569301, 101, 104, 20))
DEV_ROOTS = OLD[70:80]
MAIN_ROOTS = _draw(569801, 105, 108, 20)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _score(row):
    """Reconstruct the whole-episode event separately from early red pickup."""
    pieces = row["pieces"]
    count = sum(pieces[c]["passed"] for c in COLORS)
    passed = row["home"] and count == 3
    _require(count == row["count"] and row["passed"] is passed, "placement or withdrawal")
    spans = {}
    for c in COLORS:
        p = pieces[c]
        interval, steps = p["event_interval"], p["event_steps"]
        if interval is None:
            _require(steps == 0, "missing transfer interval")
        else:
            start, end = interval
            _require(21 <= start <= end <= 590 and end-start+1 == steps, "transfer interval")
        complete = steps >= 30 and p["progress_mm"] >= 20.
        _require(p["event"] is complete, "transfer evidence "+c)
        if complete:
            spans[c] = interval
    overlap = 0
    if "red" in spans and "green" in spans:
        a, b = spans["red"], spans["green"]
        overlap = max(0, min(a[1], b[1])-max(a[0], b[0])+1)
    event = passed and not overlap and len(spans) == 3
    _require(row["overlap_steps"] == overlap and row["same_hand_overlap"] is bool(overlap)
             and row["event"] is event, "whole-episode event")
    red = row["red"]
    first, last = red["first_pickup"], red["confirmed"]
    pickup = first is not None
    _require((21 <= first <= 121 and last == first+14) if pickup else last is None,
             "red pickup window")
    _require(red["pickup"] is pieces["red"]["pickup"] is pickup, "red pickup evidence")
    return int(event), int(pickup)


def _cells(records, name, groups, roots, seeds):
    cells, starts = {}, {}
    planned = {f"{name}_{g}_{s}_{i//10}": (g, s, roots[i:i+10])
               for g, s, i in product(groups, seeds, range(0, len(roots), 10))}
    for batch in records:
        job = batch["job"]
        _require(job in planned, "unknown or duplicate job "+job)
        g, s, panel = planned.pop(job)
        _require([r["seed"] for r in batch["rows"]] == panel, "unexpected layout panel "+job)
        _require(batch["use"] == "one" and batch["selected"] == [1140, 0], "packet prefix")
        _require(all(0 <= batch["first"][k] < 1.e-6 for k in FIRST), "start mismatch "+job)
        for r in batch["rows"]:
            root, red = r["seed"], r["red"]
            _require((r["group"], r["training"]) == (g, s), "incorrect assignment "+job)
            _require(r["total"] == 7980 and r["task_edits"] == 0, "control authority")
            target, error = red["target"], red["initial"]
            _require(target is r["targets"][0] and target is r["pieces"]["red"]["target"],
                     "red target mismatch")
            _require((isfinite(error) and error >= 0) if target else error is None, "initial XY")
            start = (target, error)
            _require(starts.setdefault(root, start) == start, "different red start "+str(root))
            cells[g, root, s] = _score(r)
    _require(not planned, "missing jobs "+str(sorted(planned)))
    return cells


def _exact(net):
    """Enumerate both tails by numbers of positive unit and double votes.

    Swapping policies on a root flips both seed differences together. A zero
    net vote doubles both multiplicities and cancels out of the probability.
    """
    magnitudes = list(map(abs, net))
    ones, twos = magnitudes.count(1), magnitudes.count(2)
    threshold = abs(sum(net))
    extreme = sum(comb(ones, i)*comb(twos, j)
                  for i, j in product(range(ones+1), range(twos+1))
                  if abs(2*i-ones + 2*(2*j-twos)) >= threshold)
    return extreme / 2**(ones+twos)


def _votes(values):
    return dict(wins=sum(x > 0 for x in values), losses=sum(x < 0 for x in values),
                ties=values.count(0))


def _tests(cells):
    comparisons = {}
    for g in MAIN[1:]:
        votes = [cells["Full", r, s][0]-cells[g, r, s][0]
                 for r in sorted(MAIN_ROOTS) for s in (3072, 3073)]
        net = [a+b for a, b in zip(votes[::2], votes[1::2])]
        comparisons["Full-"+g] = dict(
            delta=sum(net)/40, method="exact", p=_exact(net), votes=_votes(votes),
            changed=[r for r, d in zip(sorted(MAIN_ROOTS), net) if d], **_votes(net))
    # Holm by closed testing at each distinct raw p, including tied values.
    ps = [v["p"] for v in comparisons.values()]
    for v in comparisons.values():
        v["holm"] = min(1., max(p*sum(q >= p for q in ps) for p in ps if p <= v["p"]))
    return comparisons


def _compare(data, cells, groups, roots, seeds, tests):
    stats = data["statistics"]
    n = len(roots)*len(seeds)
    result = dict(episodes=len(cells), layouts=len(roots), pairs=n)
    _require(all(stats[k] == v for k, v in result.items()) and stats["seeds"] == sorted(roots)
             and stats["training"] == seeds, "panel denominators")
    _require(set(stats["counts"]) == set(groups) and set(stats["tests"]) == set(tests)
             and stats["family"] == ("primary_holm_6" if tests else "descriptive")
             and stats["primary"] == ("event" if tests else None), "comparison family")
    for i, metric in enumerate(("event", "pickup")):
        result[metric] = {}
        for g in groups:
            total = 0
            for s in seeds:
                subtotal = sum(cells[g, r, s][i] for r in roots)
                _require(stats["by_training"][str(s)]["counts"][g][metric] == subtotal,
                         f"{g}/{s} {metric} count")
                total += subtotal
            _require(stats["counts"][g][metric] == total and stats["groups"][g][metric] == total/n,
                     f"{g} {metric} total or rate")
            result[metric][g] = total
    for g in groups:
        red, ops = stats["red"][g], stats["ops"][g]
        _require(red["n"] == ops["n"] == ops["red"]["n"] == n
                 and red["pickup"] == ops["red"]["pickup"] == ops["colors"]["red"]["pickup"]
                 == result["pickup"][g], "red denominator or pickup "+g)
    _require(stats["by_layout"] == {
        str(r): {g: sum(cells[g, r, s][0] for s in seeds) for g in groups} for r in roots
    }, "per-root event counts")
    for name, expected in tests.items():
        for k, v in expected.items():
            _require(stats["tests"][name][k] == v, f"{name} {k}")
    result["tests"] = tests
    return result


def check(dev, main):
    """Raise ValueError on discrepancy. Return the independently derived counts and tests."""
    try:
        observed = {r["seed"] for b in main["records"] for r in b["rows"]}
        _require(observed.isdisjoint(OLD), "prior layout in held-out cohort")
        d = _cells(dev["records"], "v056_dev98", DEV, DEV_ROOTS, [3072])
        m = _cells(main["records"], "v056_pair99", MAIN, MAIN_ROOTS, [3072, 3073])
        _require(len(d) == 120 and len(m) == 280, "authorization counts")
        return dict(dev=_compare(dev, d, DEV, DEV_ROOTS, [3072], {}),
                    main=_compare(main, m, MAIN, MAIN_ROOTS, [3072, 3073], _tests(m)))
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"invalid or missing cross-check input: {exc}") from exc
