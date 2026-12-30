"""Daily receipts and cross-branch publication checks for protocols 81 to 86."""
from datetime import datetime
from pathlib import Path
from itertools import product
import hashlib
import json
import os
import random
import sys
import time
from zipfile import ZipFile
from science_delivery import digest,load,info_for_gate,save,raster
from dump81 import REGISTRY,paths
from export89 import configure
from stats82 import analyze82
from evidence83 import audit83
from evidence86 import audit86

ROOT=Path.cwd()
BASE=ROOT/"results/research81"
RUNS=BASE/"runs"
configure()
ALL=list(REGISTRY)
POOLED=random.Random(560812).sample(range(96000000,99000000),70)
NEW=POOLED[:20]
EXTRA=POOLED[20:]


def panel(d,name,c,out,p,version,items):
    primary=name in ("v056_confirm82","v056_expand89")
    assigned=EXTRA if name=="v056_expand89" else NEW
    verified=out["verify"]
    if primary:
        assert c["layouts"]==assigned and c["training"]==list(range(721,726))
        assert c["groups"]==["BC","I00","Fwd"] and c["tests"]==["Fwd-I00","Fwd-BC"]
        jobs=sorted(out["evaluate"]["schedule"],key=lambda j:(j["key"],j["panel"]))
        expected=list(product(c["groups"],c["training"],assigned))
        locked=out["fit"]["locked"]
        assert len(locked)==15 and out["fit"]["updates"]==0
        for t in c["training"]:
            assert len({(r["init"],r["draw"]) for r in locked.values() if r["spec"][2]==t})==1
        for j in jobs:
            r=locked[j["key"]]
            assert j["weights"]==r["sha"] and ["Hand25",j["policy"],j["training"]]==r["spec"]
        records=verified["records"]
    else:
        jobs=c["jobs"]
        assert len(jobs)==len(set(c["groups"]))==20 and len(set(c["layouts"]))==10
        assert set(verified["records"])==set(c["groups"]) and not set(POOLED)&set(c["layouts"])
        expected=[(j["policy"],j["training"],l) for j in jobs for l in c["layouts"]]
        records=[verified["records"][j["policy"]] for j in jobs]
        assert all(j["weights"]==out["fit"]["weights"][j["policy"]] for j in jobs)
        for key,m in verified["prefix"].items():
            a,b=key.split("-")
            pairs=[[r["pieces"][m["color"]]["passed"] for r in pair] for pair in
                   zip(*(verified["records"][k]["rows"] for k in (a,b)))]
            assert pairs==m["all_pairs"] and len(m["exact"])==10
            assert [r for r,x in zip(pairs,m["exact"]) if x]==m["exact_pairs"]
    def lines(rows):
        return "".join(json.dumps(dict(run_id=name,input_sha256=version,status="ok",
              id=f"{r['group']}/{r['training']}/{r['seed']}",score=int(r["bridge" if primary else "event"])))+"\n" for r in rows)
    shards,all_rows={},[]
    assert len(records)==len(jobs)==len(expected)//10
    for i,(j,record) in enumerate(zip(jobs,records)):
        assert record["job"]==j["run"] and not j["recovery"]
        rr=record["rows"]
        assert [r["seed"] for r in rr]==j["seeds"]
        assert all((r["group"],r["training"])==(j["policy"],j["training"]) for r in rr)
        assert all(r["total"]==7980 and not r["task_edits"] for r in rr)
        if primary:
            assert len(record["used"])==70 and min(record["used"])>0
        else:
            assert record["axes"]==(0 if j["policy"]=="Only25" else 70)
        path=d/f"{name}_{i}.jsonl"
        path.write_text(lines(rr),encoding="utf8")
        shards[path.name]=digest(path)
        all_rows.extend(rr)
    assert sorted(expected)==sorted((r["group"],r["training"],r["seed"]) for r in all_rows)
    if primary:
        computed=analyze82(all_rows,assigned,c["training"],c["groups"],c["tests"])
        assert computed==verified["statistics"]
        if name=="v056_expand89":
            first="v056_confirm82"
            assert result(first,"fit")==out["fit"]
            assert c["pooled"]["ordered_layouts"]==POOLED and c["pooled"]["new_layouts"]==EXTRA
            assert c["pooled"]["sha256"]==digest(RUNS/"research"/first/"plan.json")
            rows=[r for batch in result(first)["records"] for r in batch["rows"]]+all_rows
            assert len(rows)==1050
            assert analyze82(rows,POOLED,c["training"],c["groups"],c["tests"])==verified["pooled"]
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
    if name in ("v056_anchor81","v056_anchor89"):
        assigned=NEW if name=="v056_anchor81" else EXTRA
        assert result==out["evaluate"] and result["roots"]==c["layouts"]==assigned
        assert len(result["prefix"])==len(assigned)//10
        if name=="v056_anchor89":
            assert version=="4e6ced3e85e49feae9238d7bef0407ad821e4234b8cce22279edaedab905a061"
            assert c["pooled"]["ordered_layouts"]==POOLED
    elif name in ("v056_confirm82","v056_control85","v056_expand89"):
        panel(d,name,c,out,p,version,items)
        trace=load(BASE/(name+".trace.json"))
        assert trace["plan"]==version and trace["task"]==name
        assert trace["source"]==state["accepted"]["verify"]["hashes"]["result.json"]
        assert trace["script"]==digest(Path(__file__).with_name("trace87.py"))
        rec=result["records"]
        batch={r["job"]:r for r in (rec.values() if isinstance(rec,dict) else rec)}
        assert set(batch)==set(trace["batches"])
        for k,document in trace["batches"].items():
            original={r["seed"]:r for r in batch[k]["rows"]}
            assert len(document["rows"])==len({(r["color"],r["seed"]) for r in document["rows"]})==30
            for r in document["rows"]:
                old=original[r["seed"]]
                assert r["group"]==old["group"] and r["training"]==old["training"]
                assert all(r[v]==old["pieces"][r["color"]][v] for v in ("passed","event","empty"))
        for anchor,files in trace["captures"].items():
            assert len(files)==150
            if name in ("v056_control85","v056_expand89"):
                for f,h in files.items():
                    assert frozen["files"]["runs/"+anchor+"/"+f]==h
        save(d/(name+"_trace.json"),dict(sha256=digest(BASE/(name+".trace.json"))))
    elif name=="v056_motion84":
        assert result==out["evaluate"] and len(result)==len(out["fit"])==9
        assert len({(r["init"],r["draw"]) for r in out["fit"].values()})==1
        for key,r in out["fit"].items():
            assert r["seed"]==841 and r["gradients"][-1]["step"]==900 and r["sha"]==result[key]["sha"]
    else:
        assert result["verified"] and digest(BASE/result["summary"])==result["sha256"]
        data=[load(RUNS/name/file) for file in REGISTRY[name]]
        table=audit83(*data) if name=="v056_transfer83" else audit86(*data)
        (d/(name+".md")).write_text(table,encoding="utf8")
    return version,load(work/"events.json")[-1]["at"]


def result(name,stage="verify"):
    work=RUNS/"research"/name
    return load(work/load(work/"state.json")["accepted"][stage]["path"]/"out/result.json")["result"]


def publication(d,items):
    from publish88 import validate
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
    elif action=="release" and name=="v056_control85":
        run(ALL,True)
    else:
        raise ValueError("Expected receipt <id> or release v056_control85")
