"""Independently audit an exported V0.5.4 supplement directory without simulator access.

python -B src/verify58.py runs/v054s2_report/dev
Only the five named report files are read. Without NumPy, only CI bounds
are checked. All hypothesis tests and counts use the standard library.
This verifies consistency, not the authenticity of source traces or physics.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

try:
    import numpy as np
except ImportError:
    np = None


COLORS = ("red", "yellow", "green")
MODELS = ("Geo", "End", "BC", "Head", "Full")
DEV = ("Base", "Timing", "Full", "NoEdge")
FOLLOW = {"Wrist", "Clear"}
STATIC = {"Base", "Wrist", "Clear"}
NORMAL = [0, 28, 56]
SCHEDULES = [NORMAL, [0, 42, 60], [0, 18, 60]]
OUTCOMES = ("passed", "continuous", "separation", "native", "placement")
META = "run slot seed group split source timing fix edge".split()


def require(ok, *context):
    if not ok:
        raise ValueError(" | ".join(map(str, context)))


def same(got, want, label, tol=1e-10):
    if type(want) is float:
        ok = math.isclose(got, want, rel_tol=0., abs_tol=tol)
    else:
        ok = got == want
    require(ok, label, "observed", got, "expected", want)


def compare(record, expected, label):
    for k, val in expected.items():
        same(record[k], val, (label, k))


def atom(value):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    if value.startswith("["):
        return json.loads(value)
    try:
        return int(value)
    except ValueError:
        try:
            x = float(value)
        except ValueError:
            return value
        require(math.isfinite(x), "nonfinite CSV", value)
        return x


def read_table(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        data = csv.DictReader(f)
        require(len(data.fieldnames) == len(set(data.fieldnames)), name, "duplicate header")
        for row in data:
            require(None not in row and None not in row.values(), name, data.line_num)
            yield {k: atom(v) for k, v in row.items()}


def layers_for_color(rows, e, color, piece):
    # Only right-arm pickup commands have a model/geometry decomposition.
    tag = (e["group"], e["seed"], color)
    expected = 23 if color != "yellow" and piece["target"] else 0
    rows = sorted(rows, key=lambda r: r["u"])
    same([r["u"] for r in rows], list(range(expected)), (tag, "pickup indices"))
    last = floor = None
    for r in rows:
        u = r["u"]
        at = (tag, u)

        def mm(v, w, name):
            same(v, float(w), (at, name), .001)

        same(r["q"], piece["start"] + 4 + u, (at, "packet"))
        same(r["ref_is_hand"], e["source"] != "Geo" and u >= 18, (at, "hand frame"))
        require(all(r[k] in (0, 1) for k in ("edge_applied", "constrained", "limited")), at)
        prev, observed, raw = r["previous_mm"], r["observed_mm"], r["raw_z_mm"]
        if last is not None:
            mm(prev, last, "prior packet handoff")
        mm(observed - prev, r["inherited_mm"], "inherited")
        mm(raw - r["origin_mm"], r["residual_mm"], "residual")
        if r["ref_is_hand"]:
            mm(observed, r["origin_mm"], "observed frame")
        if not e["edge"] or not 8 <= u <= 17:
            require(not r["edge_applied"], at, "edge outside its window")
        if not r["edge_applied"]:
            mm(r["edge_mm"], 0., "inactive edge")
        if u == 18:
            floor = prev
        before = raw + r["edge_mm"]
        lifted = max(before, floor) if e["fix"] == "both" and u >= 18 else before
        mm(r["correction_mm"], lifted - before, "height floor")
        if e["fix"] == "free" or u < 14:
            require(not r["constrained"], at, "unexpected lock")
        if abs(lifted - before) > .003:
            require(r["constrained"], at, "missing lock")
        require(r["projection_max_mm"] + 1e-8 >= abs(r["projection_mm"]), at, "projection")
        if not r["limited"]:
            require(r["projection_max_mm"] <= .003, at, "unmarked projection")
        last = prev + r["down_mm"]
        mm(last, lifted + r["projection_mm"], "issued height")
    if rows:
        # Pre-packet observations u=15..22 are 8 samples inside the 45-step window.
        hits = sum(r["j3"] < -2.782 for r in rows[15:])
        require(hits <= piece["j3_near"] <= hits + 37, tag, "J3 count")
        peak = max(abs(r["j3"] - r["joint_request"]) for r in rows[15:])
        require(peak <= piece["max_target_delta"] + 1e-6, tag, "joint target delta")


def check_episode(e, pieces, layers, alignment):
    g, seed = e["group"], e["seed"]
    key = (g, seed)
    compare(e, dict(source=g if g in MODELS else "Full",
                    timing="base" if g in STATIC else "risk",
                    anchors=NORMAL if g in STATIC else alignment["anchors"],
                    edge=g != "NoEdge", fix="free" if g in ("Base", "Timing") else "both",
                    reset=None), key)
    if "clearance" in e or "clearance_steps" in e or g == "Clear":
        steps = 50 * sum(p["target"] for p in pieces if p["color"] != "green") if g == "Clear" else 0
        compare(e, dict(clearance=g == "Clear", clearance_steps=steps), key)
    require(e["anchors"][-1] + 58 <= 118, key, "budget")
    same(Counter(r["color"] for r in pieces), Counter(COLORS), key)
    require(all(r["c"] in COLORS for r in layers), key, "color")
    for p in pieces:
        c = p["color"]
        at = (key, c)
        compare(p, dict(start=e["anchors"][COLORS.index(c)], blocked=p["sep_pick"] > 0,
                        passed=all(p[k] for k in ("lift", "carry", "stable", "released"))), at)
        require(0 <= p["sep_pick"] <= min(115, e["sep_steps"]), at, "sep_pick")
        require(p["drift_mm"] >= 0 and (not p["stable"] or p["drift_mm"] <= 5.), at, "drift")
        final = p["low_final_mm"] >= 20 and p["mm_from_hand"] < 40
        require(not final or p["lift"], at, "last 15")
        require(not p["continuous"] or (final and p["lift"] and p["carry"]), at, "60-step check")
        require(0 <= p["j3_near"] <= 45 and p["approach_gap"] >= e["tcp_min_mm"], at)
        layers_for_color([r for r in layers if r["c"] == c], e, c, p)
    passed = e["retract"] and all(p["passed"] for p in pieces)
    compare(e, dict(passed=passed, continuous=passed and all(p["continuous"] for p in pieces),
                    placement=e["retract"] and all(p["stable"] and p["released"] for p in pieces),
                    native=e["first_native"] is not None, separation=e["sep_steps"] > 0,
                    packets=len(layers), edge_packets=sum(r["edge_applied"] for r in layers),
                    fixed_packets=sum(r["constrained"] for r in layers),
                    projected_packets=sum(r["limited"] for r in layers)), key)
    if e["native"]:
        require(1 <= e["first_native"] <= 590, key, "native step")
    require(e["native"] or not all(p["stable"] for p in pieces), key, "stable without native")
    require(0 <= e["sep_steps"] <= e["limits"] <= 570, key, "limits")
    require(0 <= e["tcp_under80"] <= e["tcp_under105"] <= 590, key, "TCP count")
    for t in (80, 105):
        same(e["tcp_min_mm"] < t, e["tcp_under" + str(t)] > 0, (key, t))


def totals(rows, keys):
    return {key: sum(r[key] for r in rows) for key in keys.split()}


def check_group(s, episodes, pieces, layers):
    g = episodes[0]["group"]
    fields = "passed continuous native placement retract separation sep_steps limits packets edge_packets fixed_packets projected_packets tcp_under105 tcp_under80"
    compare(s, totals(episodes, fields), g)
    compare(s, dict(n=len(episodes), resets=0, holds=sum(r["continuous"] for r in pieces),
                    under105=sum(r["tcp_under105"] > 0 for r in episodes),
                    under80=sum(r["tcp_under80"] > 0 for r in episodes),
                    min_link=median(r["link_min_mm"] for r in episodes),
                    min_tcp=median(r["tcp_min_mm"] for r in episodes),
                    schedule=dict(Counter("-".join(map(str, r["anchors"])) for r in episodes)),
                    failed_during_transport=sum(r["lift"] and not r["carry"] for r in pieces),
                    any_low=sum(r["lift"] and r["carry"] and not r["continuous"] for r in pieces)), g)
    for c in COLORS:
        rows = [r for r in pieces if r["color"] == c]
        fields = "target lift carry stable released passed continuous blocked sep_pick dip drop20"
        compare(s[c], totals(rows, fields), (g, c))
        same(s[c]["near_limit"], sum(r["j3_near"] > 0 for r in rows), (g, c))
    for metric, dest in [("passed", "both_right"), ("continuous", "both_right_cont")]:
        red, green = [{r["seed"] for r in pieces if r["color"] == c and r[metric]}
                      for c in ("red", "green")]
        same(s[dest], len(red & green), (g, dest))
    holds = [r for r in layers if r["c"] == "green" and r["ref_is_hand"]]
    drops = [r for r in holds if r["down_mm"] <= -10.]
    check = s["check"]
    compare(check, dict(packets=len(holds), drops=len(drops), layouts=len({r["seed"] for r in drops}),
                        inherited=sum(r["inherited_mm"] <= -10 for r in drops),
                        limited=sum(r["limited"] for r in drops), near=sum(r["j3"] < -2.782 for r in drops),
                        edge_applied=0, max_correction=max([0.] + [r["correction_mm"] for r in holds])), g)
    columns = "residual_mm inherited_mm edge_mm projection_mm down_mm projection_max_mm".split() if drops else []
    same(set(check["medians"]), set(columns), g)
    for k in columns:
        same(check["medians"][k], median(r[k] for r in drops), (g, k))


def paired(table, comparisons, episodes, seeds, adjust):
    if not seeds:
        require(not table, "unexpected contrasts without aligned seeds")
        return
    same(set(table), set(OUTCOMES), "contrast outcomes")
    for key, rows in table.items():
        same(set(rows), set(comparisons), key)
        pvalues = {}
        for name, stat in rows.items():
            a, b = name.split("-")
            diff = [int(episodes[a, s][key]) - int(episodes[b, s][key]) for s in sorted(seeds)]
            win, loss = diff.count(1), diff.count(-1)
            n = win + loss
            # Sum the binomial mass at least as far from zero as the observed difference.
            mass = sum(math.comb(n, k) for k in range(n + 1) if abs(n - 2*k) >= abs(win - loss))
            pvalues[name] = mass / (1 << n)
            compare(stat, dict(n=len(diff), wins=win, losses=loss, difference=sum(diff) / len(diff),
                               p=pvalues[name]), (key, name))
            lo, hi = stat["ci"]
            require(min(diff) <= lo <= hi <= max(diff), key, name, "CI bounds")
            if np is not None:
                rng = np.random.default_rng(580633)
                idx = rng.integers(len(diff), size=(20000, len(diff)))
                samples = np.take(diff, idx).sum(axis=1) / len(diff)
                for v, expected in zip((lo, hi), np.percentile(samples, [2.5, 97.5])):
                    same(v, float(expected), (key, name, "CI"))
        for name, p in pvalues.items():
            if adjust and key == "passed":
                # Closed form, including ties.
                adj = max(v * sum(w >= v for w in pvalues.values()) for v in pvalues.values() if v <= p)
                same(rows[name]["holm"], min(1., adj), (name, "Holm"))
            else:
                require("holm" not in rows[name], key, name, "unexpected adjustment")


def check(root):
    root = Path(root)
    doc = json.loads((root / "summary.json").read_text(encoding="utf-8-sig"))
    split = doc["split"]
    require(split in ("dev", "fresh"), "split", split)
    dev = split == "dev"
    core = set(DEV if dev else MODELS + ("Base",))
    groups = set(doc["groups"])
    require(groups in (core, core | FOLLOW), "incomplete groups", groups)
    follow = groups != core
    alignment = list(read_table(root, "alignment"))
    same(alignment, doc["alignment"], "alignment CSV")
    by_seed = {r["seed"]: r for r in alignment}
    seeds = list(by_seed)
    require(len(seeds) == len(alignment) == 20, "layouts")
    for r in alignment:
        require(r["anchors"] in SCHEDULES and min(r["t21_mm"], r["t25_mm"], r["arm_max_diff"]) >= 0,
                "alignment", r)
        same(r["aligned"], r["t21_mm"] <= 1., r["seed"])
    valid = {r["seed"] for r in alignment if r["aligned"]}
    same(doc["n_aligned"], len(valid), "aligned layouts")
    require(0 <= doc["restore_max"] <= 1e-4, "restore error")
    episodes = {}
    batches = defaultdict(set)
    for e in read_table(root, "episodes"):
        g, s = e["group"], e["seed"]
        key = (g, s)
        require(g in groups and s in by_seed and key not in episodes, "episode", key)
        same(e["split"], split, key)
        block, slot = divmod(seeds.index(s), 10)
        same(e["slot"], slot, key)
        batches[g, block].add(e["run"])
        episodes[key] = e
    same(len(episodes), len(groups)*len(seeds), "layout coverage")
    runs = {r["run"] for r in episodes.values()}
    require(len(runs) == len(batches) == 2 * len(groups) and all(len(x) == 1 for x in batches.values()),
            "one run per group and block")
    same(runs, set(doc["digests"]), "run inventory")
    pieces, layers = defaultdict(list), defaultdict(list)
    for name, by_id in (("pieces", pieces), ("layers", layers)):
        for r in read_table(root, name):
            key = (r["group"], r["seed"])
            require(key in episodes, name, key)
            compare(r, {k: episodes[key][k] for k in META}, (name, key))
            by_id[key].append(r)
    for key, e in episodes.items():
        check_episode(e, pieces[key], layers[key], by_seed[e["seed"]])
    for g in groups:
        keys = [(g, s) for s in seeds]
        check_group(doc["groups"][g], [episodes[k] for k in keys],
                    [r for k in keys for r in pieces[k]], [r for k in keys for r in layers[k]])
    expected = {g: sum(episodes[g, s]["passed"] for s in valid) for g in (DEV if dev else MODELS)}
    same(doc["aligned"], expected, "aligned passes")
    primary = ["Timing-Base", "Full-Timing", "Full-NoEdge"] if dev else ["Full-" + g for g in MODELS[:-1]]
    secondary = ["Full-Base"]
    if follow:
        secondary += ["Wrist-Base", "Clear-Wrist", "Clear-Base", "Clear-Full", "Full-Wrist"]
    paired(doc["contrasts"], primary, episodes, seeds, not dev)
    paired(doc["aligned_contrasts"], primary, episodes, valid, not dev)
    paired(doc["engineering"], secondary, episodes, seeds, False)
    print("VERIFIED", split, len(groups), "groups,", len(episodes), "episodes,",
          sum(map(len, pieces.values())), "pieces,", sum(map(len, layers.values())), "packets,",
          len(valid), "aligned layouts. CI:", "bootstrap replay" if np is not None else "bounds only")
    for name, result in doc["contrasts"]["passed"].items():
        print(name, "wins", result["wins"], "losses", result["losses"],
              "p", result["p"], "Holm", result.get("holm", "n/a"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
