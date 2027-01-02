"""VIII + V0.6. Exact layout flips include the signed 2x2 interaction in each family.

Seed repetitions stay inside the layout. Marginal pickup and TCP proximity
are descriptive only. Development is also descriptive, even if every sign agrees.
"""
from itertools import product
from pathlib import Path
from statistics import variance
import re

import numpy as np

from cross99 import _votes
from stats82 import BOOTSTRAPS, RNG_SEED, _counts, _effect, _holm, _unique
from stats94 import _ops, _require
from stats96 import _red_summary
from stats104 import _checked, _boot
from stats109 import _physical
from stats118 import OUTCOMES, _compare, _near

SEEDS = (3072, 3073)
LOW = ("BC","I00","I10","I01","I11")
PG = (*LOW, "Direct","R12","Robust")
DG = (*LOW, "Direct","R12","Repeat")
HG = ("A","B","C","D")
LOWTEST = ("I10-I00","I11-I01","I01-I00","I11-I10","I11-I00","I11-BC","I11-I10-I01+I00")
HIGHTEST = ("D-C","D-B","B-A","C-A","D-B-C+A")
PANELS = {
    "v056_dev123": (DG, SEEDS[:1], ()),
    "v056_pair124": (PG, SEEDS, LOWTEST),
    "v06_dev127": (HG, SEEDS[:1], ()),
    "v06_pair127": (HG, SEEDS, HIGHTEST),
}


def _design(layouts, groups, seeds, tests):
    roots = _unique(layouts, "layouts", numbers=True)
    seeds = _unique(seeds, "training seeds", numbers=True)
    groups = _unique(groups, "groups")
    tests = list(tests)
    _require((tuple(groups), tuple(seeds), tuple(tests)) in PANELS.values(),
             "unexpected assignments or testing family")
    _require(len(roots) == (20 if tests else 10), "incorrect panel size")
    return roots, groups, seeds, tests


def _diff(values, name):
    # Only called after validating the exact preregistered family, above.
    if "+" in name:
        a,b,cd = name.split("-")
        c,d = cd.split("+")
        return values[a] - values[b] - values[c] + values[d]
    a,b = name.split("-")
    return values[a] - values[b]


def analyze(records, layouts, groups, seeds, tests):
    roots, groups, seeds, tests = _design(layouts, groups, seeds, tests)
    batches, bank, grid, _ = _checked(records, roots, groups, seeds)
    for batch in records:
        _require(batch["reference_coefficient"] == .125, "unmatched reference coefficient")
    grid["near"] = {g:np.array([[_near(bank[g,r,s]) for s in seeds] for r in roots]) for g in groups}
    n, pairs = len(roots), len(roots) * len(seeds)
    boot = _boot(n)

    def counts(cols):
        return {g:{k:int(grid[k][g][:,cols].sum()) for k in OUTCOMES} for g in groups}

    def by_root(k):
        return {str(r):{g:int(grid[k][g][i].sum()) for g in groups} for i,r in enumerate(roots)}

    totals = counts(slice(None))
    rates = {g:{k:v/pairs for k,v in row.items()} for g,row in totals.items()}
    by_training = {str(s):dict(counts=counts(j),event={},pickup={},near={}) for j,s in enumerate(seeds)}
    contrasts = {"event":{}, "pickup":{}}
    for metric, results in contrasts.items():
        for name in tests:
            values = _diff(grid[metric],name)
            results[name] = _effect(values, roots, boot, metric=="event")
            for j,s in enumerate(seeds):
                v = values[:,j]
                by_training[str(s)][metric][name] = dict(delta=float(v.mean()), **_counts(v))
    primary = contrasts["event"]
    _holm(primary)
    red = {g:_red_summary([bank[g,r,s]["red"] for r in roots for s in seeds]) for g in groups}
    ops = {g:_ops(g,batches[g]) for g in groups}
    for g in groups:
        del ops[g]["reference"]
        ops[g].update(red=red[g],reference_fraction=.125)
        _require(ops[g]["near_episodes"] == totals[g]["near"], "near count")
    return dict(layouts=n, seeds=roots, training=seeds, pairs=pairs, episodes=len(bank),
                counts=totals, groups=rates, tests=primary, pickup_tests=contrasts["pickup"],
                primary="event", family=f"primary_holm_{len(tests)}" if tests else "descriptive",
                interaction={"event":dict(primary[tests[-1]])} if tests else {}, factors={},
                red=red, ops=ops, near_tests={}, near_family="descriptive", near_lower_is_better=True,
                by_training=by_training, by_layout=by_root("event"), near_by_layout=by_root("near"),
                bootstrap=dict(seed=RNG_SEED,draws=BOOTSTRAPS,level=.95,unit="layout"))


def _tails(net):
    """Independent exhaustive two-sided check, including absolute weights 3 and 4."""
    total = np.zeros(1, dtype=np.int16)
    for x in net:
        if x:
            total = np.concatenate((total+x,total-x))
    return float(np.mean(np.abs(total) >= abs(sum(net))))


def _contrast(cells, metric, name, roots, seeds, mult, by_seed):
    def vote(r,s):
        def get(g):
            return int(cells[g,r,s][metric])
        if name == LOWTEST[-1]:
            return (get("I11")-get("I01"))-(get("I10")-get("I00"))
        if name == HIGHTEST[-1]:
            return (get("D")-get("C"))-(get("B")-get("A"))
        a,b = name.split("-")
        return get(a)-get(b)

    rows = [[vote(r,s) for s in seeds] for r in roots]
    for j,s in enumerate(seeds):
        v = [row[j] for row in rows]
        _require(by_seed[str(s)][metric][name] == dict(delta=sum(v)/len(v), **_votes(v)),
                 "per-seed effect")
    votes = [x for row in rows for x in row]
    net = [sum(row) for row in rows]
    ordered = np.sort(mult @ net) / len(votes)
    ci = np.interp(np.array([.025,.975])*(len(ordered)-1), np.arange(len(ordered)), ordered)
    out = dict(delta=sum(net)/len(votes), votes=_votes(votes), **_votes(net), ci=ci.tolist(),
               variance=variance(net)/(len(seeds)**2), changed=[r for r,t in zip(roots,net) if t])
    if metric=="event":
        out.update(method="exact",p=_tails(net))
    return out


def verify(records, stats, layouts, groups, seeds, tests):
    """Rebuild events from interval evidence and independently enumerate layout signs."""
    roots, groups, seeds, tests = _design(layouts, groups, seeds, tests)
    n = len(roots)
    pairs = n * len(seeds)
    result = dict(pairs=pairs, episodes=pairs*len(groups), layouts=n, seeds=roots, training=seeds,
                  primary="event", family=f"primary_holm_{len(tests)}" if tests else "descriptive",
                  near_tests={},near_family="descriptive",near_lower_is_better=True,
                  bootstrap=dict(seed=650617,draws=20000,level=.95,unit="layout"))
    _require(all(stats[k] == v for k,v in result.items()),"changed design")
    bank, panels, jobs = {}, {}, set()
    for batch in records:
        job, rows = batch["job"], batch["rows"]
        _require(job not in jobs and len(rows)==10 and batch["reference_coefficient"] == .125,
                 "duplicate, incomplete or unmatched job")
        jobs.add(job)
        order = tuple(r["seed"] for r in rows)
        start = order,batch["source"]["restore.json"]
        _require(panels.setdefault(frozenset(order),start)==start and len(panels)<=n//10,
                 "inconsistent restore or slot order")
        _require(batch["use"]=="one" and batch["selected"]==[1140,0], "prefix mismatch")
        for row in rows:
            key = row["group"],row["seed"],row["training"]
            _require(key not in bank and (key[0],key[2]) == (rows[0]["group"],rows[0]["training"]),
                     "duplicate or heterogeneous batch")
            _require(row["total"]==7980 and row["task_edits"]==0,"control authority")
            near = int(row["min_mm"] < 105)
            _require(_near(row)==near,"near evidence")
            bank[key] = dict(_physical(row),near=near)
    _require(set(bank)==set(product(groups,roots,seeds)), "incorrect assignment grid")
    totals = {g:{k:sum(bank[g,r,s][k] for r,s in product(roots,seeds)) for k in OUTCOMES} for g in groups}
    _require(stats["counts"]==totals, "group counts")
    _require(stats["groups"]=={g:{k:v/pairs for k,v in c.items()} for g,c in totals.items()},"rates")
    by_seed = stats["by_training"]
    _require(set(by_seed)==set(map(str,seeds)), "missing training seed")
    for s in seeds:
        expected = {g:{k:sum(bank[g,r,s][k] for r in roots) for k in OUTCOMES} for g in groups}
        _require(by_seed[str(s)]["counts"]==expected,"seed totals")
    for metric,label in (("event","by_layout"),("near","near_by_layout")):
        per_root = {str(r):{g:sum(bank[g,r,s][metric] for s in seeds) for g in groups} for r in roots}
        _require(stats[label]==per_root,"layout totals")
    for g in groups:
        op = stats["ops"][g]
        rows = [r for b in records for r in b["rows"] if r["group"]==g]
        _require(op["n"]==pairs and op["total"]==7980*pairs and op["fifth_total"]==1596*pairs and
                 op["reference_fraction"]==.125 and op["task_edits"]==0,"operational denominator")
        _require(op["near_episodes"]==totals[g]["near"] and
                 op["min_mm"]==min(r["min_mm"] for r in rows),"proximity summary")
        _require(_red_summary([r["red"] for r in rows])==op["red"]==stats["red"][g], "red summary")
        for c in ("red","yellow","green"):
            for k in ("pickup","transport","event","passed","empty","dip","slip","separated"):
                _require(op["colors"][c][k]==sum(r["pieces"][c][k] for r in rows),c+" "+k)
        for k in ("edits","edit_fifth","edit_steps","strict","home"):
            _require(op[k]==sum(r[k] for r in rows), "control counts")
    draws = np.random.default_rng(650617).integers(n,size=(20000,n))
    mult = np.stack([(draws==i).sum(1) for i in range(n)],axis=1)
    for metric,label in (("event","tests"),("pickup","pickup_tests")):
        check = {name:_contrast(bank,metric,name,roots,seeds,mult,by_seed) for name in tests}
        if metric=="event":
            ps = [v["p"] for v in check.values()]
            for v in check.values():
                v["holm"] = min(1.,max(p*sum(q>=p for q in ps) for p in ps if p<=v["p"]))
        _require(set(stats[label])==set(tests), "wrong test family")
        for name,expected in check.items():
            _compare(stats[label][name],expected,name)
        result[label]=check
    if tests:
        _require(set(stats["interaction"])=={"event"}, "missing interaction")
        _compare(stats["interaction"]["event"],result["tests"][tests[-1]],"interaction")
    else:
        _require(stats["interaction"]=={}, "development must be descriptive")
    result["counts"] = totals
    return result


def check(d,name,c,out,p,version,items):
    """Local replay of job/weight identity, physical evidence, shards and test denominators."""
    from check118 import shards
    from science_delivery import digest, load, save
    frozen = load(p)
    plan, files = frozen["plan"], frozen["files"]
    _require(digest(p) == version and plan["campaign"] == c and plan["run_id"] == name,
             "frozen plan mismatch")
    _require(digest(Path(__file__)) == files["src/stats124.py"], "statistics implementation changed")
    groups, seeds, tests = PANELS[name]
    cfg = c["budget_policy"]
    roots = cfg["layouts" if tests else "dev"]
    _require(c["layouts"] == roots and c["groups"] == list(groups)
             and c["training"] == list(seeds) and c["tests"] == list(tests), "unregistered panel")
    result = out["verify"]
    records, saved = result["records"], result["statistics"]
    count = len(roots)*len(seeds)*len(groups)
    _require(len(records)*10 == count == plan["budget"]["episodes"] == cfg["assigned"][name],
             "wrong job budget")
    jobs = {j["run"]:j for j in c["jobs"]}
    _require(len(jobs) == len(records) == len(c["jobs"]), "duplicate jobs")
    weights = {}
    for b in records:
        tag = b["job"]
        _require(re.fullmatch(re.escape(name)+r"_[A-Za-z0-9_]+",tag) is not None and tag in jobs,
                 "unexpected shard")
        j = jobs.pop(tag)
        g,s = j["policy"],j["training"]
        _require(j["seeds"] == [r["seed"] for r in b["rows"]] and
                 all((r["group"],r["training"]) == (g,s) for r in b["rows"]), "job mismatch")
        _require(j["use"] == "one" and not j["recovery"] and j["fallback"] is True,
                 "unexpected authority")
        _require(weights.setdefault((g,s),j["weights"]) == j["weights"], "weights changed between panels")
        _require(files[f'weights/{j["dir"]}/{j["key"]}.pt'] == j["weights"], "wrong checkpoint")
        _require(b["source"]["vision100.json"] == b["locator"]["sha"] and b["locator"]["enabled"],
                 "target localization evidence")
        objects = b["objects"]
        _require(len(objects)==30, "missing object record")
        by_obj = {(o["group"],o["training"],o["seed"],o["color"]):o for o in objects}
        _require(len(by_obj)==30, "repeated object")
        for row in b["rows"]:
            for color,piece in row["pieces"].items():
                obj = by_obj.pop((g,s,row["seed"],color))
                _require(all(obj[k] == piece[k] for k in ("target","event","empty","passed")),
                         "object evidence")
    _require(not jobs, "unexecuted jobs")
    args = roots, groups, seeds, tests
    _require(analyze(records,*args) == saved, "summary mismatch")
    independent = verify(records,saved,*args)
    save(d / (name+"_physical.json"),independent)
    expected = [f"{g}_{s}_{r}" for g,s,r in product(groups,seeds,roots)]
    for metric in ("scores","near"):
        shards(d,name,metric,records,expected,p,version,items)
