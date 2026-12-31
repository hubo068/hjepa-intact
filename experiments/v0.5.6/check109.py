"""Reporting-host checks against preregistered roots, inputs, uptake, physical events."""
from itertools import product
import os
import json
import random
from pathlib import Path
from science_delivery import digest,load,save
from review109 import RUNS,BASE,FIT,DEV,ROOTS,PAIR,DETAIL,result
from stats109 import analyze,verify,MAIN,TESTS,DEVGROUPS,DEVTESTS,SEEDS,REFERENCE
from cross99 import _score

BASELINE="v056_fit97"


def audit(d,name,c,out,p,version,items):
    frozen=load(p)
    plan,files=frozen["plan"],frozen["files"]
    cfg=c["budget_policy"]
    assert (cfg["hours"],cfg["episodes"],cfg["max_gpus"])==(6,260,4)
    assert cfg["layouts"]==random.Random(5610901).sample(range(115000000,120000000),20)
    assert cfg["seeds"]==[3072,3073] and cfg["allocation"]=={FIT:4800,DEV:5800,ROOTS:800,PAIR:9400}
    if name!=DETAIL:assert plan["budget"]["gpu_seconds"]==cfg["allocation"][name]
    if name==PAIR:
        # The capture wrapper also imports the dormant rollout delegate.
        # Its source is transitively pinned via the accepted DEV plan.
        dependency=RUNS/"research"/DEV/"plan.json"
        capture=load(RUNS/"research"/ROOTS/"plan.json")
        assert capture["files"]["runs/research/"+DEV+"/plan.json"]==digest(dependency)
        assert files["src/trial108.py"]==load(dependency)["files"]["src/trial108.py"]
    if name in (ROOTS,PAIR):
        cards,wall,n=(2,400,2) if name==ROOTS else (3,2350,16)
        assert c["device_schedule"]==dict(visible=list(range(cards)),withheld=[3],wall_limit=wall,
            max_device_seconds=cards*wall,indices=[list(range(i,n,cards)) for i in range(cards)])
        assert cards*wall<=plan["budget"]["gpu_seconds"]
        assert all(t["script"]=="src/reserve111.py" for t in plan["tasks"])
        for script in ("reserve111.py","probe111.py","test_reserve111.py","launch111.sh"):
            assert digest(Path(__file__).with_name(script))==files["src/"+script]
    assert cfg["dev_groups"]==list(DEVGROUPS) and cfg["main"]==list(MAIN)
    assert cfg["tests"]==list(TESTS) and cfg["dev_tests"]==list(DEVTESTS)
    if name!=FIT:assert cfg==load(RUNS/"research"/FIT/"plan.json")["plan"]["campaign"]["budget_policy"]
    for tag,sha in cfg["old"].items():
        assert digest(RUNS/"research"/tag/"plan.json")==sha
    for k,h in files.items():
        if k.startswith("runs/research/"):
            base=BASE.parent/"v055i" if k.startswith("runs/research/v055i_screen/") else BASE
            assert digest(base/k)==h,k
        if k.startswith("src/"):
            f=Path(__file__).with_name(Path(k).name)
            if f.exists():assert digest(f)==h,k
    assert files["artifacts/v01/split.json"]==load(RUNS/"research"/BASELINE/"plan.json")["files"]["artifacts/v01/split.json"]
    meta=result("v056_fit92","pilot")["meta"]
    assert meta["dev_seeds"]==cfg["dev"]
    allroots=meta["dev_seeds"]+meta["train_seeds"]+meta["excluded_train_seeds"]+cfg["layouts"]
    assert len(set(allroots))==len(allroots)==100
    for prior in ("v056_pair104","v056_pair99","v056_pair93"):
        assert set(cfg["layouts"]).isdisjoint(result(prior)["statistics"]["seeds"])
    v=out["verify"]
    if name==DETAIL:
        from explain110 import aggregate
        assert out["evaluate"]==v and out["pilot"]["G6_3072"]==v["G6_3072"]
        assert plan["budget"]=={"cpu":5} and out["fit"]=={"episodes":0,"updates":0}
        trained=result(FIT,"fit")
        offline=result(FIT)
        assert len(v)==10 and set(v)==set(trained)
        for k,report in v.items():
            assert trained[k]["sha"]==files["weights/"+trained[k]["source"]+"/"+k+".pt"]
            assert report["summary"]==aggregate(report["rows"])
            assert len(report["rows"])==10
            a=report["summary"]["action"]
            assert a["all"]["n"]==1140 and a["tail"]["n"]==30
            assert a["same"]["n"]+a["cross"]["n"]+a["idle"]["n"]==1110
            assert abs(a["all"]["mm"]-offline[k]["pred"]["mm"])<.0001
            for i,r in enumerate(report["rows"]):
                assert i==r["root"] and r["action"]["all"]["n"]==114
                assert abs(r["action"]["all"]["mm"]-offline[k]["pred"]["by_root"][i])<.0001
            rel=report["summary"]["relation"]
            if k[:2] in ("G5","G6"):
                for x in rel.values():
                    assert x["n"]==sum(x[n] for n in ("tp","fp","fn","tn"))
                assert rel["all"]["n"]==rel["taught"]["n"]+rel["other"]["n"]
            else:assert rel is None
        return
    if name==FIT:
        assert v==out["evaluate"] and meta==out["pilot"]["meta"]
        probes=out["pilot"]["probes"]
        assert all(probes["G6"][loss+"_"+module]>0 for loss in ("execute","relation") for module in ("h0","adapter"))
        assert len(v)==14 and plan["budget"]["updates"]==8*600
        trained=out["fit"]
        assert len(trained)==len({r["sha"] for r in trained.values()})==10
        for s in SEEDS:
            t="C101_"+str(s)
            original=result(BASELINE,"fit")[t]
            assert trained[t]==dict(original,source=BASELINE)
            assert files["weights/"+BASELINE+"/"+t+".pt"]==original["sha"]
            assert abs(v[t]["pred"]["mm"]-result(BASELINE)[t]["xyz_mm"])<1e-5
            for g in DEVGROUPS[1:]:
                k=f"{g}_{s}"
                r=trained[k]
                assert r["name"]==g and r["seed"]==s and r["source"]==FIT and r["draw"]==original["draw"]
                assert r["init"]==trained[f"G3_{s}"]["init"] and r["base_sha"]==original["sha"]
                assert r["init"]["base"]==r["after"]["base"]
                assert [j["step"] for j in r["logs"]]==[1,300,600]
                for mod in ("h0","adapter","relation"):
                    enabled=mod!="relation" or g in ("G5","G6")
                    assert (r["init"][mod]!=r["after"][mod])==enabled
                    assert all((x["grad"][mod]>0)==enabled for x in r["logs"])
                a=r["valid"]
                assert a["n15"]>0 and (a["nexec"]==a["n15"] if g=="G6" else not a["nexec"])
                assert bool(a["nrel"])==(g in ("G5","G6")) and bool(a["nend"])==(g!="G3")
            for g in set(DEVGROUPS)|set(MAIN):
                x=v[f"{g}_{s}"]
                for metric in ("pred","ref","roll","copy"):
                    r=x[metric]
                    assert len(r["by_root"])==10 and abs(sum(r["by_root"])/10-r["mm"])<.0001
        return
    if name==ROOTS:
        assert c["layouts"]==v["roots"]==cfg["layouts"] and len(v["prefix"])==2
        assert set(v["prefix"])=={j["run"] for j in c["panels"]}
        return
    groups,tests,roots=(DEVGROUPS,DEVTESTS,cfg["dev"]) if name==DEV else (MAIN,TESTS,cfg["layouts"])
    assert c["groups"]==list(groups) and c["tests"]==list(tests) and c["training"]==list(SEEDS)
    assert c["layouts"]==roots and c["reference"]=={g:REFERENCE[g] for g in groups}
    args=(roots,groups,SEEDS,tests)
    n=len(roots)*len(groups)*2
    assert n==plan["budget"]["episodes"]==out["evaluate"]["episodes"]
    assert n==len(v["records"])*10 and out["fit"]["updates"]==0
    assert len(out["pilot"]["smoke"])==len(groups)*2
    assert analyze(v["records"],*args)==v["statistics"]
    independent=verify(v["records"],v["statistics"],*args)
    save(d/(name+"_physical.json"),independent)
    trained=result(FIT,"fit")
    shards={}
    combined=[]
    for j,b in zip(c["jobs"],v["records"],strict=True):
        g,s=j["policy"],j["training"]
        tag=f"{'G6' if g in ('G6Half','G6Zero') else g}_{s}"
        assert j["key"]==tag and j["dir"]==trained[tag]["source"]
        assert j["weights"]==trained[tag]["sha"]==out["fit"]["weights"][tag]
        assert files["weights/"+j["dir"]+"/"+tag+".pt"]==j["weights"]
        assert j["fallback"] and not j["recovery"] and j["use"]=="one"
        assert b["reference_coefficient"]==REFERENCE[g] and b["locator"]["enabled"]
        assert b["selected"]==[1140,0] and max(b["first"].values())<1.e-6
        assert b["source"]["vision100.json"]==b["locator"]["sha"]
        assert j["run"]==b["job"] and [r["seed"] for r in b["rows"]]==j["seeds"]
        if name==PAIR:
            for k,h in result(ROOTS)["prefix"][j["anchor"]].items():
                assert files["runs/"+j["anchor"]+"/"+k]==h
        lines=[]
        for r in b["rows"]:
            assert (r["group"],r["training"])==(g,s) and r["total"]==7980 and not r["task_edits"]
            assert [v["direct"] or v["used"] for v in r["visual"]]==r["targets"]
            lines.append(json.dumps(dict(id=f'{g}_{s}_{r["seed"]}',run_id=name,input_sha256=version,
                status="ok",score=int(_score(r)[0])))+"\n")
        target=d/(j["run"]+".jsonl")
        target.write_text("".join(lines),encoding="utf8")
        shards[target.name]=digest(target)
        combined+=lines
    ids=[f"{g}_{s}_{root}" for g,s,root in product(groups,SEEDS,roots)]
    path=d/(name+"_scores.jsonl")
    path.write_text("".join(combined),encoding="utf8")
    manifest=d/(name+"_shards.json")
    save(manifest,dict(shards=shards))
    pathcfg=d/(name+"_input.json")
    save(pathcfg,dict(experiment=dict(run_id=name,input=os.path.relpath(p,d),input_sha256=version,
          results=path.name,shards=manifest.name,min_score=0,max_score=1,expected_ids=ids)))
    items.append((name+"_scores","research",pathcfg))
