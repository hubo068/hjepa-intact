"""Machine-check each authenticated receipt and recompute paired statistics locally."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from zipfile import ZipFile
from itertools import product
from science_delivery import digest,load,info_for_gate,save
from dump81 import paths
from export94 import configure,BRANCHES as ALL
from review88 import result,BASE,RUNS
from stats94 import analyze,LAYOUTS,ONLINE,TESTS,SEEDS
from pushfit90 import protocol
from original90 import COMMIT

configure()
CORE,PUSH,FIT,ROOTS,PAIR=ALL


def panel(d,name,c,out,p,version,items):
    verified=out["verify"]
    assert c["layouts"]==LAYOUTS and c["tests"]==list(TESTS) and c["primary"]=="event"
    assert c["groups"]==list(ONLINE) and c["training"]==list(SEEDS)
    expected=list(product(ONLINE,SEEDS,LAYOUTS))
    records=verified["records"]
    assert analyze(records)==verified["statistics"]
    jobs=c["jobs"]
    weights=out["fit"]["weights"]
    train=result(FIT,"fit")
    assert len(weights)==20 and len(out["pilot"])==24 and out["evaluate"]["episodes"]==480
    frozen=load(p)["files"]
    for k,h in weights.items():
        assert h==train[k]["sha"]==frozen[f"weights/{FIT}/{k}.pt"]
    for j in jobs:
        key=("Hand" if j["policy"] in ("Direct2","Copy2") else j["policy"])+"_"+str(j["training"])
        assert j["key"]==key and weights[key]==j["weights"] and j["dir"]==FIT
    post=load(BASE/(name+".red95.json"))
    assert post["task"]==name and post["plan"]==version
    assert post["script"]==digest(Path(__file__).with_name("red95.py"))
    assert post["inspect"]==digest(Path(__file__).with_name("trace87.py"))
    assert post["source"]==load(p.parent/"state.json")["accepted"]["verify"]["hashes"]["result.json"]
    red={(r["group"],r["training"],r["seed"]):r for r in post["rows"]}
    assert len(red)==len(post["rows"])==480 and set(red)==set(expected)
    for r in records:
        assert not any(r["first"].values())
        for sample in r["rows"]:
            test=red[sample["group"],sample["training"],sample["seed"]]
            assert test["color"]=="red" and test["target"]==bool(sample["targets"][0])
            assert all(test[k]==sample["pieces"]["red"][k] for k in ("event","passed","empty"))
    for anchor,files in result(ROOTS)["prefix"].items():
        for f,h in files.items():
            assert frozen["runs/"+anchor+"/"+f]==h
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


def verify(d,name,items):
    work = RUNS / "research" / name
    with ZipFile(BASE/(name+".zip")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert sorted(archive.namelist()) == sorted(list(manifest)+["manifest.json"])
        assert set(manifest)=={f.relative_to(BASE).as_posix() for f in paths(BASE,name)}
        for key, h in manifest.items():
            assert (BASE/key).resolve().is_relative_to(BASE.resolve())
            assert digest(BASE/key) == h == hashlib.sha256(archive.read(key)).hexdigest()
    p = work / "plan.json"
    frozen = load(p)
    plan = frozen["plan"]
    c = plan["campaign"]
    state = load(work / "state.json")
    version = digest(p)
    assert c["blind_access"] is False and plan["run_id"] == name == state["run_id"]
    assert state["status"] == "done" and version == state["plan_sha256"]
    assert digest(work/"events.json") == state["events_sha256"]
    assert not any(state["remaining"].values())
    assert len(state["attempts"]) == len(plan["tasks"]) == len(state["accepted"])
    out = {}
    for node in plan["tasks"]:
        k = node["id"]
        ref = state["accepted"][k]
        file = work / ref["path"] / "out/result.json"
        assert file.resolve().is_relative_to(work.resolve()) and digest(file) == ref["hashes"]["result.json"]
        r = load(file)
        assert r["stage"] == k and r["plan"] == version
        out[k] = r["result"]
    def rel(file):
        return os.path.relpath(file, d)
    config = d / (name+"_ops.json")
    save(config, dict(progress=dict(events=rel(work/"events.json"), run_id=name,
         expected_version=version, expected_total=len(out), max_age_s=86400, max_idle_s=1800, require_done=True)))
    items.append((name+"_run", "ops", config))
    result=out["verify"]
    assert c["author_revision"]==COMMIT and c["episode_limit"]==480
    assert c["total_gpu_seconds_cap"]==57600 and sum(c["allocation"].values())==52200
    assert plan["budget"].get("gpu_seconds",0)==c["allocation"][name]
    if name==CORE:
        assert result["actor"]==2913300 and result["total"]==20947778
        assert result["version"]==COMMIT and result["perturbation"][0]==0 and min(result["perturbation"][1:])>0
    elif name==PUSH:
        assert result==out["evaluate"]==out["fit"]
        assert result["metadata"]["protocol"]==protocol()
        assert result["metadata"]["source"]==frozen["files"]["cache/v056/push90/pusht90.npz"]
        assert result["fit"]["steps"]==128 and len(result["fit"]["gradients"])==6
        assert result["validation"]["windows"]==64 and len(result["validation"]["trajectories"])==8
    elif name==FIT:
        meta=out["pilot"]["meta"]
        assert len(set(meta["train_seeds"]+meta["dev_seeds"]+meta["excluded_train_seeds"]))==80
        assert meta["train_windows"]==3638 and meta["dev_windows"]==1070
        assert len(c["groups"])==23 and len(result)==46 and result==out["evaluate"]
        assert c["online"]==list(ONLINE) and c["contrasts"]==list(TESTS)
        for s in SEEDS:
            runs=[out["fit"][g+"_"+str(s)] for g in c["groups"]]
            assert len({r["draw"] for r in runs})==1
            for r in runs:
                assert r["init"]!=r["after"] and r["seed"]==s
                assert [j["step"] for j in r["logs"]]==[1,300,600]
                assert all(j["gradients"]["actor"]>0 for j in r["logs"])
                g=r["name"]
                e=result[g+"_"+str(s)]
                assert len(e["by_root_mm"])==10 and abs(sum(e["by_root_mm"])/10-e["xyz_mm"])<.001
    elif name==ROOTS:
        assert result==out["evaluate"] and result["roots"]==LAYOUTS and len(result["prefix"])==2
    else:
        assert name==PAIR
        panel(d,name,c,out,p,version,items)
    return version,load(work/"events.json")[-1]["at"]


def publication(d,items):
    from publish94 import validate
    validate(d,items)


def run(branches, release=False):
    if not __debug__ or not branches or not set(branches)<=set(ALL):
        raise ValueError("use reviewed branch ids under normal Python")
    d = BASE / ("check_"+str(time.time_ns()))
    d.mkdir()
    items, versions, completed = [], {}, []
    for branch in branches:
        v, end = verify(d, branch, items)
        versions[branch] = v
        completed.append(datetime.fromisoformat(end).timestamp())
    if release:
        assert branches == ALL
        publication(d, items)
    ahead = max(completed)-time.time()
    if 0 < ahead <= 60:
        time.sleep(ahead+.2)
    receipts = info_for_gate(d, items)
    save(d/"source.json", dict(versions=versions, checks=receipts))
    print(d.name, receipts)


if __name__=="__main__":
    action,name=sys.argv[1:]
    if action=="receipt":
        run([name])
    elif action=="release" and name=="v056_pair93":
        run(ALL,True)
    else:
        raise ValueError("Expected receipt <id> or release v056_pair93")
