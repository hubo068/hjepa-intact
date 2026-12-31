"""Independent check of the exact 3-seed sign permutation, event definitions, weights and shards."""
import os
import json
from itertools import product
from math import comb
from pathlib import Path
from cross99 import _cells, _score, _require, _votes, _draw, OLD, DEV_ROOTS
from science_delivery import save, digest, load
from review104 import FORK,FIT,DEV,ROOTS,PAIR,BASE,RUNS,result

MAIN=("Stable","StableNoF","StableNoI","StableNone","C101","Split","I00","BC")
SUB=("Swing","Axis","Shape","NoSwing","NoAxis","NoShape","Vis","Stable")
SEEDS=[3072,3073,3074]
ROOT_IDS=_draw(5610401,110,115,30)
assert set(ROOT_IDS).isdisjoint(OLD+_draw(569801,105,108,20))


def _exact(net):
    """Count the two tails by enumerating choices among roots with net votes 1,2,3."""
    a,b,c=(sum(abs(v)==q for v in net) for q in (1,2,3))
    assert all(abs(v)<=3 for v in net)
    count=sum(comb(a,i)*comb(b,j)*comb(c,k)
          for i,j,k in product(range(a+1),range(b+1),range(c+1))
          if abs(2*i-a+2*(2*j-b)+3*(2*k-c))>=abs(sum(net)))
    return count/(2**(a+b+c))


def independent(cells):
    tests={}
    for g in MAIN[1:]:
        votes=[cells["Stable",r,s][0]-cells[g,r,s][0] for r in sorted(ROOT_IDS) for s in SEEDS]
        net=[sum(votes[i:i+3]) for i in range(0,90,3)]
        tests["Stable-"+g]=dict(delta=sum(net)/90,method="exact",p=_exact(net),votes=_votes(votes),
            changed=[r for r,d in zip(sorted(ROOT_IDS),net) if d],**_votes(net))
    ps=[v["p"] for v in tests.values()]
    for v in tests.values():
        v["holm"]=min(1.,max(p*sum(q>=p for q in ps) for p in ps if p<=v["p"]))
    return tests


def _compare(data, cells, groups, roots, seeds, tests):
    stats = data["statistics"]
    n = len(roots)*len(seeds)
    result = dict(episodes=len(cells), layouts=len(roots), pairs=n)
    _require(all(stats[k] == v for k, v in result.items()) and stats["seeds"] == sorted(roots)
             and stats["training"] == seeds, "panel denominators")
    _require(set(stats["counts"]) == set(groups) and set(stats["tests"]) == set(tests)
             and stats["family"] == ("primary_holm_7" if tests else "descriptive")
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



def audit(d,name,c,out,p,version,items):
    frozen=load(p)
    plan=frozen["plan"]
    files=frozen["files"]
    for k,h in files.items():
        if k.startswith("runs/research/") and k.split("/")[2] in (FORK,FIT,DEV,ROOTS,"v056_dev98","v056_fit97","v056_pair99","v056_fit92","v056_pair93"):
            assert digest(BASE/k)==h,k
        if k.startswith("src/"):
            f=Path(__file__).with_name(Path(k).name)
            if f.exists():assert digest(f)==h,k
    cfg=c["budget_policy"]
    assert (cfg["hours"],cfg["episodes"],cfg["gpus"])==(12,900,4)
    assert cfg["main"]==list(MAIN) and cfg["seeds"]==SEEDS and cfg["layouts"]==ROOT_IDS
    if name=="v056_repair103":
        import shadowfix103
        assert plan["budget"]=={"cpu":5} and out["evaluate"]==out["verify"]
        shadowfix103.compare(result(FIT,"pilot")["shadow"],out["verify"])
        return
    assert sum(cfg["allocation"].values())<=43200 and cfg["allocation"][name]==plan["budget"]["gpu_seconds"]
    if name!=FORK:
        assert cfg==load(RUNS/"research"/FORK/"plan.json")["plan"]["campaign"]["budget_policy"]
    z=out["verify"]
    if name==FIT:
        assert out["evaluate"]==z and len(z)==31 and len(c["training"])==23
        assert plan["budget"]["updates"]==23*600
        assert set(z)==set(out["fit"])==set(c["all"])
        for seed in SEEDS:
            rr=[r for r in out["fit"].values() if r["seed"]==seed]
            assert len({r["draw"] for r in rr})==1
            assert len({r["init"] for r in rr if r["name"] not in MAIN[5:]})==1
        for k,r in out["fit"].items():
            if k not in c["training"]:
                assert r["sha"]==files[f'weights/{r["source"]}/{k}.pt']==result(r["source"],"fit")[k]["sha"]
            else:
                assert r["source"]==FIT
            o=c["options"].get(r["name"])
            if o:
                assert r["after"]!=r["actor"]
                for log in r["logs"]:
                    assert log["gradients"]["actor"]>0
                    assert (log["gradients"]["forward"]>0)==o["forward"]
                    assert ("local" in log["terms"])==o["local"]
            assert abs(sum(z[k]["by_root_mm"])/10-z[k]["xyz_mm"])<.001
        from shadow100 import summarize as summarize_actions
        shadow=out["pilot"]["shadow"]
        assert (shadow["tables"],shadow["captions"])==summarize_actions(shadow["rows"])
        assert len(shadow["batches"])==4
        for b in shadow["batches"]:
            assert b["packets"]==1140 and b["errors"]["shared_ref"]<=1.e-6
            assert b["errors"]["raw"]<=1.e-4 and b["errors"]["projected"]<=1.e-4
            for k,h in b["source"].items():
                assert files["runs/"+b["job"]+"/"+k]==h
        for n,r in out["pilot"]["inverse"].items():
            assert r["views_l1"]>0
            if n in ("Stable","Vis"):
                assert r["measured_l1"]==r["tracking_l1"]==r["prev_l1"]==r["perturb_loss"]==0
            else:
                assert r["tracking_l1"]>0
        return
    if name==ROOTS:
        assert z==out["evaluate"] and z["roots"]==ROOT_IDS and len(z["prefix"])==3
        return
    jobs=c["jobs"]
    nd={FORK:100,DEV:80,PAIR:720}[name]
    assert len(z["records"])==len(jobs)==nd//10 and out["evaluate"]["episodes"]==nd
    assert len({j["run"] for j in jobs})==len(jobs)
    expected=[]
    all_lines=[]
    shards={}
    sources={}
    for b,j in zip(z["records"],jobs):
        assert j["run"]==b["job"] and j["use"]=="one" and not j["recovery"]
        assert b["selected"]==[1140,0] and max(b["first"].values())<1e-6
        assert [r["seed"] for r in b["rows"]]==j["seeds"]
        if name in (DEV,PAIR):
            assert b["locator"]["enabled"]==(name==PAIR)
            assert b["source"]["vision100.json"]==b["locator"]["sha"]
            for i in range(3):
                for kind in ("direct","eligible","used"):
                    assert sum(r["visual"][i][kind] for r in b["rows"])==b["locator"][kind][i]
                for r in b["rows"]:
                    state=r["visual"][i]
                    assert not (state["direct"] and state["used"])
                    assert state["used"]==(state["eligible"] and name==PAIR)
                    assert (state["direct"] or state["used"])==r["targets"][i]
        for entry in ([j["prefix"],j["suffix"]] if "prefix" in j else [j]):
            tag=entry["key"]
            src=entry["dir"]
            if src not in sources:sources[src]=result(src,"fit")
            assert files[f"weights/{src}/{tag}.pt"]==entry["weights"]==sources[src][tag]["sha"]
        lines=[]
        for r in b["rows"]:
            assert r["total"]==7980 and not r["task_edits"]
            assert (r["group"],r["training"])==(j["policy"],j["training"])
            num=_score(r)[0]
            lines.append(json.dumps(dict(id=f'{b["job"]}/{r["seed"]}',run_id=name,
                input_sha256=version,status="ok",score=num))+"\n")
        expected.extend(f'{j["run"]}/{s}' for s in j["seeds"])
        path=d/(b["job"]+".jsonl")
        path.write_text("".join(lines),encoding="utf8")
        shards[path.name]=digest(path)
        all_lines.extend(lines)
    assert len(set(expected))==nd
    scores=d/(name+"_scores.jsonl")
    scores.write_text("".join(all_lines),encoding="utf8")
    manifest=d/(name+"_shards.json")
    save(manifest,dict(shards=shards))
    check=d/(name+"_input.json")
    save(check,dict(experiment=dict(run_id=name,input=os.path.relpath(p,d),input_sha256=version,results=scores.name,
        shards=manifest.name,min_score=0,max_score=1,expected_ids=expected)))
    items.append((name+"_scores","research",check))
    if name==FORK:
        from forkreport100 import summarize
        save(d/"branch_review.json",summarize(z,result("v056_dev98")))
        return
    from stats104 import analyze,loss_cube
    groups,roots,seeds=(MAIN,ROOT_IDS,SEEDS) if name==PAIR else (SUB,DEV_ROOTS,[3072])
    assert c["layouts"]==roots and c["training"]==seeds and list(groups)==c["groups"]
    assert all(j["fallback"]==(name==PAIR) for j in jobs)
    assert analyze(z["records"],roots,groups,seeds,c["tests"])==z["statistics"]
    cells=_cells(z["records"],name,groups,roots,seeds)
    save(d/(name+"_independent.json"),_compare(z,cells,groups,roots,seeds,independent(cells) if name==PAIR else {}))
    if name==DEV:
        assert z["cube"]==loss_cube(z,result("v056_dev98")) and z["common"]==10
    else:
        assert nd+sum(result(n,"evaluate")["episodes"] for n in (DEV,FORK))==cfg["episodes"]
        for j in jobs:
            for k,h in result(ROOTS)["prefix"][j["anchor"]].items():
                assert files["runs/"+j["anchor"]+"/"+k]==h
