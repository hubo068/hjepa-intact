"""Verify paired authority, sample exposure and each numerical shard on the host."""
import os
from itertools import product
import json
from science_delivery import digest,save,load
from stats96 import CUBE,MAIN,TESTS,analyze
from review99 import FIT,DEV,PAIR,ROOTS,OLD,REPLAY,BASE,RUNS,result


def audit(d,name,c,out,p,version,items):
    frozen=load(p)
    policy=c["budget_policy"]
    assert policy["episodes"] in (400,600) and policy["gpus"]==4
    assert sum(policy["allocation"].values())<=policy["gpu_hours"]*3600
    assert policy["allocation"][name]==frozen["plan"]["budget"]["gpu_seconds"]
    assert list(TESTS)==policy["tests"] and list(MAIN)==policy["main"]
    assert policy["seeds"]==[3072,3073]
    if name!=FIT:
        assert policy==load(RUNS/"research"/FIT/"plan.json")["plan"]["campaign"]["budget_policy"]
    for k,h in frozen["files"].items():
        if k.startswith("runs/research/") and k.split("/")[2] in (FIT,REPLAY,DEV,ROOTS,OLD):
            assert digest(BASE/k)==h
    verified=out["verify"]
    if name==FIT:
        meta=result(OLD,"pilot")["meta"]
        assert out["pilot"]["normalizer"]==meta["stats_sha256"]
        assert set(c["groups"])==set(CUBE+MAIN[:4]) and c["seeds"]==policy["seeds"]
        assert verified==out["evaluate"] and len(verified)==len(out["fit"])==24
        old=result(OLD,"fit")
        for seed in c["seeds"]:
            suffix="_"+str(seed)
            fit=[out["fit"][g+suffix] for g in c["groups"]]
            assert len({r["init"] for r in fit})==1
            for r in fit:
                assert r["draw"]==old["Hand"+suffix]["draw"]==old["Split"+suffix]["draw"]
                assert r["actor"]==old["Hand"+suffix]["init"] and r["after"]!=r["actor"]
                assert [j["step"] for j in r["logs"]]==[1,300,600]
                for stage in r["logs"]:
                    assert stage["gradients"]["actor"]>0
                    assert (stage["gradients"]["forward"]>0)==(r["name"] not in ("DropF","NoneAux"))
                    assert ("local" in stage["terms"])==(r["name"] not in ("DropI","NoneAux"))
                m=verified[r["name"]+suffix]
                assert len(m["by_root_mm"])==10 and abs(sum(m["by_root_mm"])/10-m["xyz_mm"])<.001
        return
    if name==ROOTS:
        assert verified==out["evaluate"] and verified["roots"]==policy["layouts"]
        assert len(verified["prefix"])*10==len(set(policy["layouts"]))
        return
    assert name in (DEV,PAIR)
    dev=name==DEV
    assert c["groups"]==policy["dev_groups" if dev else "main"]
    assert c["training"]==policy["dev_seeds" if dev else "seeds"]
    assert c["tests"]==([] if dev else list(TESTS))
    assert c["layouts"]==(result(REPLAY)["roots"] if dev else policy["layouts"])
    assert not set(result(REPLAY)["roots"])&set(policy["layouts"])
    jobs=c["jobs"]
    expected=list(product(c["groups"],c["training"],c["layouts"]))
    assert out["evaluate"]["episodes"]==len(expected)
    if not dev:
        assert len(expected)+result(DEV,"evaluate")["episodes"]==policy["episodes"]
    records=verified["records"]
    assert analyze(records,c["layouts"],c["groups"],c["training"],c["tests"])==verified["statistics"]
    frozen=frozen["files"]
    trained={k:result(k,"fit") for k in (OLD,FIT)}
    assert len(out["pilot"])==len(out["fit"]["weights"])==len(c["groups"])*len(c["training"])
    for j in jobs:
        k=j["policy"]+"_"+str(j["training"])
        src=OLD if j["policy"] in MAIN[4:] else FIT
        assert j["key"]==k and j["dir"]==src and j["use"]=="one"
        assert out["fit"]["weights"][k]==j["weights"]==trained[src][k]["sha"]==frozen[f"weights/{src}/{k}.pt"]
        if not dev:
            for f,h in result(ROOTS)["prefix"][j["anchor"]].items():
                assert frozen["runs/"+j["anchor"]+"/"+f]==h
    def lines(rows):
        return "".join(json.dumps(dict(run_id=name,input_sha256=version,status="ok",
              id=f"{r['group']}/{r['training']}/{r['seed']}",score=int(r["event"])))+"\n" for r in rows)
    shards,all_rows={},[]
    assert len(records)==len(jobs)==len(expected)//10
    for i,(j,record) in enumerate(zip(jobs,records)):
        assert record["job"]==j["run"] and not j["recovery"]
        rr=record["rows"]
        assert [r["seed"] for r in rr]==j["seeds"]
        assert all((r["group"],r["training"])==(j["policy"],j["training"]) for r in rr)
        assert all(r["total"]==7980 and not r["task_edits"] for r in rr)
        assert len(record["used"])==70 and not j["recovery"]
        path=d/f"{name}_{i}.jsonl"
        path.write_text(lines(rr),encoding="utf8")
        shards[path.name]=digest(path)
        all_rows.extend(rr)
    assert sorted(expected)==sorted((r["group"],r["training"],r["seed"]) for r in all_rows)
    scores=d/(name+"_scores.jsonl")
    scores.write_text(lines(all_rows),encoding="utf8")
    manifest=d/(name+"_shards.json")
    save(manifest,dict(shards=shards))
    config=d/(name+"_input.json")
    save(config,dict(experiment=dict(run_id=name,input=os.path.relpath(p,d),input_sha256=version,results=scores.name,
         shards=manifest.name,min_score=0,max_score=1,expected_ids=[f"{g}/{t}/{l}" for g,t,l in expected])))
    items.append((name+"_scores","research",config))
