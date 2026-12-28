"""V0.6 matched 2x2 trial. Read-only CLI. JSON is written to stdout.

python -B v06/protocol60.py
python -B v06/protocol60.py --n 100 400 600 --q 0.10 0.15 --delta 0.05 --alpha 0.025
python -B v06/protocol60.py --csv episodes.csv --seeds frozen_seeds.txt

The plan contains one unique nonnegative integer per line, with no header.
The CSV contains seed,group,success, one first episode per layout and group.
Keep different repetitions, fault schedules and populations in separate files.
The two primary tests are D-C and D-B, Holm family alpha 0.05.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random


GROUPS = {"A": "H0+BC", "B": "HJ+BC", "C": "H0+INTACT", "D": "HJ+INTACT"}
PRIMARY = {"D-C": (3, 2), "D-B": (3, 1)}
BOOT_SEED = 605001
BOOT_DRAWS = 50_000
FAMILY_ALPHA = 0.05


def _pmf(n, p):
    """Binomial probabilities by recurrence from the mode, including endpoints."""
    if p == 0:
        return [1.0] + [0.0] * n
    if p == 1:
        return [0.0] * n + [1.0]
    mode = min(n, int((n + 1) * p))
    mass = [0.0] * (n + 1)
    mass[mode] = 1.0
    for k in range(mode, 0, -1):
        mass[k - 1] = mass[k] * k * (1 - p) / ((n - k + 1) * p)
    for k in range(mode, n):
        mass[k + 1] = mass[k] * (n - k) * p / ((k + 1) * (1 - p))
    total = math.fsum(mass)
    return [x / total for x in mass]


def _critical(m, alpha):
    """Largest k with 2 * P(Binomial(m, 1/2) <= k) <= alpha, or -1."""
    num, den = alpha.as_integer_ratio()
    limit = (num << m) // (2 * den)
    tail, term = 0, 1
    for k in range(m // 2 + 1):
        tail += term
        if tail > limit:
            return k - 1
        term = term * (m - k) // (k + 1)
    raise AssertionError("alpha must be below one")


def power(n, q, delta=0.05, alpha=0.025):
    """Exact unconditional rejection probability for one paired contrast.

    q=P(discordance), delta=P(win)-P(loss). These inputs are proportions.
    Sum over discordant counts M and both rejection tails conditional on M.
    The default alpha is the conservative first Holm threshold for two tests.
    """
    if not isinstance(n, int) or n < 1 or not 0 <= abs(delta) <= q <= 1 or not 0 < alpha < 1:
        raise ValueError("require integer N >= 1, |delta| <= q <= 1 and 0 < alpha < 1")
    if q == 0:
        return 0.0
    theta = 0.5 * (1 + abs(delta) / q)
    terms = []
    for m, weight in enumerate(_pmf(n, q)):
        if not weight:
            continue
        k = _critical(m, alpha)
        if k >= 0:
            conditional = _pmf(m, theta)
            rejection = math.fsum(conditional[:k + 1]) + math.fsum(conditional[m - k:])
            terms.append(weight * rejection)
    return min(1.0, math.fsum(terms))


def _seed(s, where):
    value = s.strip()
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{where}: expected a nonnegative integer layout seed")
    return int(value)


def parse_inputs(plan_text, csv_text):
    by_seed = {}
    for line, value in enumerate(plan_text.splitlines(), 1):
        s = _seed(value, f"plan line {line}")
        if s in by_seed:
            raise ValueError(f"duplicate plan seed {s}")
        by_seed[s] = {}
    if not by_seed:
        raise ValueError("empty seed plan")
    reader = csv.reader(io.StringIO(csv_text, newline=""), strict=True)
    columns = [c.strip() for c in next(reader, [])]
    required = ("seed", "group", "success")
    if not set(required) <= set(columns) or len(set(columns)) != len(columns) or "" in columns:
        raise ValueError("CSV requires distinct headers including seed,group,success")
    indexes = [columns.index(k) for k in required]
    for record in reader:
        where = f"CSV line {reader.line_num}"
        if len(record) != len(columns):
            raise ValueError(f"{where}: wrong number of columns")
        raw, group, y = (record[i].strip() for i in indexes)
        s = _seed(raw, where)
        if s not in by_seed:
            raise ValueError(f"{where}: unplanned seed {s}")
        if group not in GROUPS or y not in ("0", "1"):
            raise ValueError(f"{where}: group must be A/B/C/D and success must be 0/1")
        if group in by_seed[s]:
            raise ValueError(f"{where}: duplicate seed {s} group {group}")
        by_seed[s][group] = int(y)
    for s, values in by_seed.items():
        missing = set(GROUPS) - values.keys()
        if missing:
            raise ValueError(f"seed {s}: missing groups {sorted(missing)}")
    return [tuple(values[g] for g in GROUPS) for values in by_seed.values()]


def mcnemar(wins, losses):
    """Two-sided exact binomial test of equiprobable discordance directions."""
    m = wins + losses
    tail = sum(math.comb(m, k) for k in range(min(wins, losses) + 1))
    return min(1.0, (2 * tail) / (1 << m))


def holm(pvalues):
    corrected = {}
    bound = 0.0
    for j, key in enumerate(sorted(pvalues, key=pvalues.get)):
        bound = max(bound, (len(pvalues) - j) * pvalues[key])
        corrected[key] = min(bound, 1.0)
    return corrected


def _effects(totals, n):
    a, b, c, d = totals
    return {
        "D-C": 100 * (d - c) / n,
        "D-B": 100 * (d - b) / n,
        "B-A": 100 * (b - a) / n,
        "C-A": 100 * (c - a) / n,
        "D-A": 100 * (d - a) / n,
        "H_main": 50 * ((b - a) + (d - c)) / n,
        "I_main": 50 * ((c - a) + (d - b)) / n,
        "interaction": 100 * (d - b - c + a) / n,
    }


def _percentile(sorted_values, p):
    pos = (len(sorted_values) - 1) * p
    left, right = math.floor(pos), math.ceil(pos)
    return sorted_values[left] + (pos - left) * (sorted_values[right] - sorted_values[left])


def analyze(rows, draws=BOOT_DRAWS):
    """Resample whole four-outcome layout vectors jointly, preserving pairing."""
    if not rows or draws < 1:
        raise ValueError("nonempty paired sample and positive bootstrap count required")
    n = len(rows)
    counts = list(map(sum, zip(*rows)))
    effects = _effects(counts, n)
    replicates = {k: [] for k in effects}
    rng = random.Random(BOOT_SEED)
    for _ in range(draws):
        # Group identical drawn vectors for faster summation. Each draw is a layout.
        patterns = Counter(rng.choices(rows, k=n))
        totals = [sum(r[j] * num for r, num in patterns.items()) for j in range(4)]
        for k, v in _effects(totals, n).items():
            replicates[k].append(v)
    intervals = {}
    for k, values in replicates.items():
        values.sort()
        intervals[k] = {"pp": effects[k], "ci95_pp": [_percentile(values, p) for p in (0.025, 0.975)]}
    tests = {}
    for key, (candidate, control) in PRIMARY.items():
        wins = sum(r[candidate] > r[control] for r in rows)
        losses = sum(r[candidate] < r[control] for r in rows)
        both = sum(r[candidate] == r[control] == 1 for r in rows)
        tests[key] = dict(wins=wins, losses=losses, both_success=both,
                          both_failed=n-both-wins-losses, p_exact=mcnemar(wins, losses))
    adjusted = holm({k: v["p_exact"] for k, v in tests.items()})
    for key, p in adjusted.items():
        tests[key].update(p_holm=p, reject_holm=p <= FAMILY_ALPHA)
    return dict(layouts=n, episodes=4*n, groups=GROUPS,
                successes=dict(zip(GROUPS, counts)),
                success_pct={g: 100 * c / n for g, c in zip(GROUPS, counts)},
                effects=intervals, primary=tests, family_alpha=FAMILY_ALPHA,
                bootstrap=dict(unit="layout", draws=draws, seed=BOOT_SEED,
                               method="pointwise percentile, unadjusted, linear quantiles"),
                caveat="Sparse discordance can give degenerate bootstrap intervals. Use the two Holm tests for primary inference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--n", type=int, nargs="+")
    parser.add_argument("--q", type=float, nargs="+")
    parser.add_argument("--delta", type=float)
    parser.add_argument("--alpha", type=float)
    args = parser.parse_args()
    if bool(args.csv) != bool(args.seeds):
        parser.error("--csv and --seeds must be supplied together")
    try:
        if args.csv:
            if any(arg is not None for arg in (args.n, args.q, args.delta, args.alpha)):
                parser.error("power-only arguments cannot modify the frozen tests")
            seeds, raw = args.seeds.read_bytes(), args.csv.read_bytes()
            report = analyze(parse_inputs(seeds.decode("utf-8-sig"), raw.decode("utf-8-sig")))
            report.update(seeds_sha256=hashlib.sha256(seeds).hexdigest(),
                          csv_sha256=hashlib.sha256(raw).hexdigest())
        else:
            delta = 0.05 if args.delta is None else args.delta
            alpha = 0.025 if args.alpha is None else args.alpha
            report = dict(delta=delta, alpha_per_contrast=alpha,
                          power=[dict(n=n, q=q, power=power(n, q, delta, alpha))
                                 for q in (args.q or [0.10, 0.15])
                                 for n in (args.n or [100, 400, 600])])
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
