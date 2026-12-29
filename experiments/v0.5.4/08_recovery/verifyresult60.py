"""Read-only audit of score60 CSVs and optional heldout diagnostics.

python -B src/verifyresult60.py runs/v054d_report
Native success, contact evidence, withdrawal and distances are supplied by the
CSV scorer. This script checks aggregation and logic, not raw physics traces.
"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

METHODS = ("off", "old", "fixed", "guard", "obs", "intact")
COLORS = ("red", "yellow", "green")
ACTIONS = ("continue", "relift", "regrab")
RISKS = ("dip", "empty", "slip")
STATES = (*RISKS, "held", "unknown")


def check(ok, *context):
    if not ok:
        raise ValueError(" ".join(map(str, context)))


def match(got, expected, key):
    if isinstance(expected, dict):
        check(isinstance(got, dict) and got.keys() == expected.keys(), key, "keys", list(expected))
        for k, v in expected.items():
            match(got[k], v, key+"."+k)
    elif isinstance(expected, list):
        check(isinstance(got, list) and len(got) == len(expected), key, "length")
        for i, v in enumerate(expected):
            match(got[i], v, f"{key}[{i}]")
    elif isinstance(expected, float):
        check(type(got) in (int, float) and abs(got-expected) < 1e-12, key, got, "!=", expected)
    else:
        check(type(got) == type(expected) and got == expected, key, got, "!=", expected)


def table(path, keys, flags, ints=(), floats=()):
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        check(len(set(reader.fieldnames)) == len(reader.fieldnames), path, "duplicate header")
        for r in reader:
            check(None not in r and None not in r.values(), path, reader.line_num)
            for k in flags:
                r[k] = {"True": True, "False": False}[r[k]]
            for k in ("seed", *ints):
                r[k] = int(r[k])
            for k in floats:
                r[k] = float(r[k])
                check(math.isfinite(r[k]) and r[k] >= 0, path, reader.line_num, k)
            key = tuple(r[k] for k in keys)
            check(key not in out, path, "duplicate", key)
            out[key] = r
    return out


def stats(ep, seeds, field="passed"):
    n = len(seeds)
    if not n:
        return None
    y = {m: np.array([int(ep[s, m][field]) for s in sorted(seeds)]) for m in METHODS}
    idx = np.random.default_rng(600539).choice(n, (20_000, n))
    pairs = {}
    for m in METHODS[:-1]:
        diff = y["intact"] - y[m]
        w, l = (int(np.count_nonzero(diff == i)) for i in (1, -1))
        # Under the null, discordances form an unbiased random walk.
        mass = np.array([1.])
        for _ in range(w+l):
            mass = np.convolve(mass, [.5, .5])
        p = float(mass[np.abs(2*np.arange(w+l+1)-w-l) >= abs(w-l)].sum())
        ci = np.percentile(diff[idx].sum(1)/n, [2.5, 97.5]).tolist()
        pairs[m] = dict(wins=w, losses=l, ties=n-w-l, delta=float(diff.mean()), ci95=ci, p_exact=p)
    raw = [r["p_exact"] for r in pairs.values()]
    for r in pairs.values():
        r["p_holm"] = min(1., max(p*sum(t >= p for t in raw) for p in raw if p <= r["p_exact"]))
    return dict(n=n, groups={m: int(y[m].sum()) for m in METHODS}, paired=pairs)


def costs(c, q, found):
    u = q-4-28*c
    check(23 <= u <= 32, "bad decision clock", c, q)
    retry = (145,145,145,145,145,140,130,130,120,120)[u-23]
    return [130-5*(u-23), 120, retry if found else 50]


def status(p):
    check(all(type(p[k]) is bool for k in ("passed", "stable", "released"))
          and p["passed"] == (p["stable"] and p["released"])
          and math.isfinite(p["drift"]) and p["drift"] >= 0
          and (not p["stable"] or p["drift"] <= 5.), "physical status", p)


def piece(p, e, c):
    status(p)
    m, a, color = e["method"], p["action"], COLORS[c]
    check((p["run"], p["slot"], p["passed"], a) ==
          (e["run"], e["slot"], e[color], e[color+"_action"]), "piece mismatch", p)
    check(not p["found"] or a == "regrab", "found", p)
    check(not p["aborted"] or (p["found"] and c < 2 and m in METHODS[3:]), "abort", p)
    check(not p["evidence"] or (p["target"] and (a != "regrab" or p["found"])), "evidence", p)
    if a == "-":
        check(p["cost"] == 0 and p["q"] == "" and
              p["truth"] == p["label"] == p["fixed"] == "-", "inactive", p)
    else:
        check(m != "off" and p["target"] and p["label"] in RISKS and p["truth"] in STATES
              and p["fixed"] == ("relift" if p["label"] == "dip" else "regrab")
              and p["cost"] == costs(c, int(p["q"]), p["found"])[ACTIONS.index(a)], "choice", p)
    if a != "-" and m in ("obs", "intact"):
        check(0 <= float(p["prob"]) <= 1 and 0 <= float(p["steps"]) <= 180
              and p["zero"] in ACTIONS and (p["zero"] == a or (m == "intact" and c != 1)), "model", p)
    else:
        check(a == p["fixed"] and p["zero"] == "-" and p["prob"] == p["steps"] == "", "rule", p)


def group(ep, ps):
    counts = {k: sum(e[k] for e in ep) for k in
              ("passed","strict","native","home","sep_steps","aborts","choices",*COLORS)}
    active = [e for e in ep if e["choices"]]
    def count(field, condition=lambda p: True):
        return Counter(p[field] for p in ps if condition(p))
    return dict(counts, limits=sum(bool(e["sep_steps"]) for e in ep),
                changed=sum(bool(e["guard_steps"]) for e in ep), chosen_runs=len(active),
                chosen_pass=sum(e["passed"] for e in active), min_tcp_mm=min(e["min_tcp_mm"] for e in ep),
                actions=count("action"), success=count("action", lambda p:p["passed"]),
                truth=count("truth"), cause=count("label"), override=sum(p["fixed"] != p["action"] for p in ps),
                zero_changed=sum(p["zero"] not in ("-",p["action"]) for p in ps),
                slips=count("action", lambda p:p["truth"] == "slip"))


def first_alerts(audit, ps):
    alerts, seen = {}, set()
    for r in audit["rows"]:
        s, c = r["seed"], r["c"]
        p = ps[s, "off", COLORS[c]]
        check(0 <= c < 3 and (s,c) not in seen and all(r[k] == p[k] for k in ("run","slot","target")), "off", s,c)
        seen.add((s,c))
        if not r["target"]:
            continue
        check([f["u"] for f in r["frames"]] == list(range(20,33)), "clock", s,c)
        for f in r["frames"]:
            if f["u"] >= 23 and f["new"] in RISKS:
                q = 4+28*c+f["u"]
                if s not in alerts or q < alerts[s][0]:
                    alerts[s] = q,c,f["new"],f["truth"]
                break
    check(len(seen) == 120, "off coverage")
    return alerts


def heldout(data, ps, alerts=None):
    rows = data["records"]
    n = len(rows)
    seeds = {r["seed"] for r in rows}
    check(len(seeds) == len({r["id"] for r in rows}) == n, "duplicate heldout seed/id")
    check(alerts is None or seeds == alerts.keys(), "heldout coverage")
    modes = (*ACTIONS,"fixed","obs","intact","hindsight")
    for r in rows:
        s, c, q = r["seed"], r["c"], r["q"]
        check(c in range(3) and ps[s,"off",COLORS[c]]["target"] and r["alert"] is True
              and r["split"] == "heldout" and r["injection"] == "none" and 0 <= r["restore_max"] <= 1e-4
              and r["feature_q"] == (-1 if c == 1 else 26+28*c) < q and r["label"] in RISKS
              and r["truth"] in STATES, "heldout metadata", s)
        if alerts is not None:
            check(alerts[s] == (q,c,r["label"],r["truth"]), "not first off alert", s)
        end = min(170, 5*((60 if c == 0 else 118)-q))
        detail = r["detail"]
        check(len(detail) == 3 and end >= 120, "branch count", s)
        for k, d in enumerate(detail):
            status(d)
            check(d["end"] == end and (type(d["found"]) is bool if k == 2 else d["found"] is None),
                  "branch metadata", s,k)
        actual = [int(d["passed"]) for d in detail]
        steps = costs(c, q, detail[2]["found"])
        match(r["success"], actual, str(s)+".success")
        check(r["cost"] == steps and max(steps) <= end, "branch steps", s)
        utility = np.array(actual)-.10*np.array(steps)/180.
        expected = {name:i for i,name in enumerate(ACTIONS)}
        expected.update(fixed=1 if r["label"] == "dip" else 2, hindsight=int(utility.argmax()))
        check(r["predictions"].keys() == {"obs","intact"}, "prediction keys", s)
        for m, pred in r["predictions"].items():
            p, t = (np.asarray(pred[k], float) for k in ("prob","cost"))
            check(p.shape == t.shape == (3,) and np.all((p >= 0)&(p <= 1)&(t >= 0)&(t <= 180)), "bounds", s,m)
            u = p-.10*t/180.
            match(pred["utility"], u.tolist(), str(s)+"."+m+".utility")
            expected[m] = int(u.argmax())
            match(pred["action"], expected[m], str(s)+"."+m+".action")
        match(r["choices"], expected, str(s)+".choices")
    check(data["results"].keys() == set(modes), "heldout policies")
    realized = {}
    for m in modes:
        a = [r["choices"][m] for r in rows]
        wins = [r["success"][i] for r,i in zip(rows,a)]
        steps = [r["cost"][i] for r,i in zip(rows,a)]
        report = dict(passed=sum(wins), count=n, cost=sum(steps)/n if n else None,
                      actions=Counter(ACTIONS[i] for i in a))
        if n and m in ("obs","intact"):
            def errors(pred, observed):
                return [r["predictions"][m][pred][k]-r[observed][k] for r in rows for k in range(3)]
            report.update(brier=sum(x*x for x in errors("prob","success"))/(3*n),
                          mae=sum(map(abs, errors("cost","cost")))/(3*n))
        match(data["results"][m], report, "heldout."+m)
        realized[m] = sum(y-.10*t/180. for y,t in zip(wins,steps))/n if n else None
    return dict(count=n, mean_realized_utility=realized)


def verify(root):
    keys = ("seed","method")
    ep = table(root/"episodes.csv", keys, ("passed","strict","native","home",*COLORS),
               ("slot","sep_steps","aborts","guard_steps","choices"), ("min_tcp_mm",))
    ps = table(root/"pieces.csv", (*keys,"color"),
               ("target","aborted","found","evidence","stable","released","passed"), ("slot",), ("drift","cost"))
    al = table(root/"alignment.csv", ("seed",), ("aligned",), floats=("t21_mm",))
    seeds = {s for s, in al}
    check(len(seeds) == 40 and len(ep) == 240 and len(ps) == 720, "panel sizes")
    check(all(r["aligned"] == (r["t21_mm"] <= 1.) for r in al.values()), "alignment")
    aligned = {s for s in seeds if al[s,]["aligned"]}
    runs = {e["run"] for e in ep.values()}
    check(len(runs) == 24 and all(runs) and len({(e["run"],e["slot"]) for e in ep.values()}) == 240,
          "batch slots")
    groups = {}
    for m in METHODS:
        rows = [ep[s,m] for s in seeds]
        check(set(Counter(e["run"] for e in rows).values()) == {10}, "batch sizes", m)
        active = []
        for e in rows:
            s = e["seed"]
            check(e["slot"] == ep[s,"off"]["slot"] in range(10) and 0 <= e["sep_steps"] <= 570
                  and 0 <= e["guard_steps"] <= (118 if m in METHODS[3:] else 0), "episode", s,m)
            pieces = [ps[s,m,color] for color in COLORS]
            for c,p in enumerate(pieces):
                piece(p,e,c)
                if p["action"] != "-":
                    active.append(p)
            passed = e["home"] and all(p["passed"] for p in pieces)
            check(e["passed"] == passed and e["strict"] == (passed and all(p["evidence"] for p in pieces))
                  and (not passed or e["native"]) and e["aborts"] == sum(p["aborted"] for p in pieces)
                  and e["choices"] == sum(p["action"] != "-" for p in pieces), "episode logic", s,m)
        groups[m] = group(rows,active)
    def read(name):
        return json.loads((root/name).read_text(encoding="utf-8-sig"))
    expected = dict(primary=stats(ep,seeds), strict=stats(ep,seeds,"strict"), native=stats(ep,seeds,"native"),
                    aligned=stats(ep,aligned), n_aligned=len(aligned), groups=groups, verified_steps=570*len(ep))
    match(read("summary.json"), expected, "summary")
    report = dict(verified=True, episodes=len(ep), pieces=len(ps), aligned=len(aligned),
                  passed=expected["primary"]["groups"])
    if (root/"heldout.json").exists():
        alerts = first_alerts(read("off_replay.json"), ps) if (root/"off_replay.json").exists() else None
        report["heldout"] = heldout(read("heldout.json"),ps,alerts)
        report["first_alerts_checked"] = alerts is not None
    return report


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), allow_nan=False))
