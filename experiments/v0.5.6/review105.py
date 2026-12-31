"""Validate the authenticated supplement IV-A records independently on the reporting host."""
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
from export105 import configure,BRANCHES as ALL
from review88 import result,BASE,RUNS
from original90 import COMMIT

configure()
A,PAIR=ALL
PRIOR="v056_pair93"
OLD="v056_fit92"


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
    assert c["author_revision"]==COMMIT
    assert c["prior_sha"]==digest(RUNS/"research"/PRIOR/"plan.json")
    import math,statistics
    assert plan["budget"]=={"cpu":5} and c["episodes"]==c["gpu_seconds"]==c["updates"]==0
    assert c["base_revision"]=="cc8049954d6b88a00549b5bc0a376df20de56915"
    assert out["fit"]["updates"]==0 and out["evaluate"]==result
    if name==PAIR:
        return sweep(d,p,version,items,plan,frozen["files"],out)
    assert out["pilot"]=={"C100_3072":result["C100_3072"]}
    assert c["tests"]==["Pred","Copy","Roll","Bank","Teacher","Masked","Ref"]
    assert set(result)=={f"{g}_{s}" for g,s in product(("C100","C101","Stable"),(3072,3073))}
    assert len(set(c["roots"]))==10
    files=frozen["files"]
    for run,sha in c["protocol_sha"].items():
        assert digest(RUNS/"research"/run/"plan.json")==sha
        assert load(RUNS/"research"/run/"plan.json")["files"]["artifacts/v01/split.json"]==files["artifacts/v01/split.json"]
    for k,h in files.items():
        if k.startswith("runs/research/"):
            base=BASE.parent/"v055i" if k.startswith("runs/research/v055i_screen/") else BASE
            assert digest(base/k)==h,k
        f=Path(__file__).with_name(Path(k).name)
        if k.startswith("src/") and f.exists():assert digest(f)==h,k
    from review88 import result as prior
    meta=prior(OLD,"pilot")["meta"]
    assert meta["dev_seeds"]==c["roots"] and set(c["roots"]).isdisjoint(meta["train_seeds"])
    assert len(set(meta["train_seeds"]))==34
    manifest={}
    lines=[]
    for key,x in result.items():
        source=c["group_sources"][key]
        assert source==("v056_fit101" if key.startswith("Stable") else "v056_fit97")
        assert files[f"weights/{source}/{key}.pt"]==prior(source,"fit")[key]["sha"]
        assert abs(x["full_mm"]-prior(source)[key]["xyz_mm"])<.00001
        assert set(x["cells"])==set(c["tests"])
        shard=[]
        for method,y in x["cells"].items():
            assert y["all"]["n"]==2220
            if method=="Pred":assert y["all"]["mean"][3:]==[0,0,0]
            if method=="Teacher":assert y["state_rmse"]==0
            if method=="Copy":assert y["intent_rms"]==0
            for group in ("all","same","cross","idle","same_taught","same_other"):
                a=y[group]
                assert len(a["by_root"])==10 and a["n"]==sum(v[0] for v in a["by_root"])
                for j,col in enumerate(zip(*a["by_root"])):
                    if j and a["n"]:
                        t=math.fsum(col)/a["n"]
                        assert math.isclose(t,a["mean"][j-1],abs_tol=1e-10) and t>=0
            for i,root in enumerate(c["roots"]):
                row=y["all"]["by_root"][i]
                assert row[0]==222
                for parent,children in [("all",("same","cross","idle")),("same",("same_taught","same_other"))]:
                    for j,value in enumerate(y[parent]["by_root"][i]):
                        assert math.isclose(sum(y[t]["by_root"][i][j] for t in children),value,abs_tol=1e-8)
                shard.append(json.dumps(dict(id=f"{key}_{method}_{root}",run_id=name,input_sha256=version,
                    status="ok",score=row[1]/row[0]))+"\n")
        a=x["contrast"]
        assert a["roots"]==c["roots"] and a["q"]==4
        assert set(a["groups"])=={"green","color","shift","wait"}
        for cond,g in a["groups"].items():
            sample=[row for row in a["rows"] if row["condition"]==cond]
            assert len(sample)==g["n"]==len({r["root"] for r in sample})
            assert set(r["root"] for r in sample)<=set(c["roots"])
            assert len(sample)==(a["paired"] if cond=="green" else a["red"])
            for cell in ("RR","NR","RN","NN"):
                stats=g["cells"][cell]
                for k in ("xy_mm","fifth_mm","fifth_along_mm","jaw","left_mm","along_mm"):
                    vals=[r["cells"][cell][k] for r in sample if r["cells"][cell][k] is not None]
                    if vals:assert math.isclose(statistics.mean(vals),stats[k],abs_tol=1e-8)
                    else:assert stats[k] is None
                v=[r["cells"][cell]["fifth_along_mm"] for r in sample]
                assert stats["toward"]==sum(t is not None and t>0 for t in v)
                assert stats["directions"]==sum(t is not None for t in v)
            for r in sample:
                cells=r["cells"]
                assert cells["RR"]["fifth_mm"]==0
                if cells["NN"]["fifth_along_mm"] is not None:
                    assert math.isclose(cells["NN"]["fifth_along_mm"],sum(cells[k]["fifth_along_mm"] for k in ("NR","RN")),abs_tol=1e-7)
        f=d/(key+".jsonl")
        f.write_text("".join(shard),encoding="utf8")
        manifest[f.name]=digest(f)
        lines+=shard
    ids=[f"{k}_{t}_{r}" for k,t,r in product(sorted(result),c["tests"],c["roots"])]
    assert len(ids)==420
    (d/"metrics.jsonl").write_text("".join(lines),encoding="utf8")
    save(d/"shards.json",dict(shards=manifest))
    save(d/"check.json",dict(experiment=dict(run_id=name,input=rel(p),input_sha256=version,results="metrics.jsonl",
        shards="shards.json",min_score=0,max_score=100000,expected_ids=ids)))
    items.append(("goal_scores","research",d/"check.json"))
    return version,load(work/"events.json")[-1]["at"]


def sweep(d,p,version,items,plan,files,out):
    from collections import defaultdict
    from math import isclose,fsum
    from review88 import result as prev
    a=load(RUNS/"research"/A/"plan.json")
    assert plan["campaign"]["source"]==digest(RUNS/"research"/A/"plan.json")
    assert plan["campaign"]["roots"]==a["plan"]["campaign"]["roots"]
    for k,h in a["files"].items():
        assert files[k]==h,k
    for k,h in files.items():
        if k.startswith("src/") and Path(__file__).with_name(Path(k).name).exists():
            assert digest(Path(__file__).with_name(Path(k).name))==h
    assert out["fit"]["updates"]==0 and out["pilot"]["updates"]==0
    t=out["pilot"]
    assert t["actor_frozen"] and min(t[k] for k in ("h0_gradient","adapter_gradient","normalized_change"))>0
    assert out["verify"].keys()==prev(A).keys()
    baseline=None
    for k,v in out["verify"].items():
        index=set()
        by=defaultdict(list)
        for r in v["rows"]+v["skipped"]:
            key=tuple(r[f] for f in ("root","packet","arm","channel","axis"))
            assert key not in index
            index.add(key)
            root,t,arm,ch,axis=key
            j=["red","yellow","green"].index(r["color"])
            assert arm==int(j!=1) and 0<=root<10 and 0<=t-28*j<54
            assert ch in ("block","paper") and axis in ("x","y")
            if "reason" in r:
                assert r["reason"]=="block_workspace" and ch=="block"
                continue
            assert isclose(r["net_mm"]+r["ref_mm"],r["total_mm"],abs_tol=1e-8)
            assert all(abs(r[f+"_mm"])<=r[f+"_xyz_mm"]+1e-8 for f in ("net","ref","total"))
            by[r["color"],r["skill"],ch].append(r)
        if baseline is None:baseline=index
        assert baseline==index and len(index)==4*1620
        assert v["counts"]==dict(active=1620,valid=len(v["rows"]),skipped=len(v["skipped"]),attempts=len(index))
        for g in v["groups"]:
            part=by.pop((g["color"],g["skill"],g["channel"]))
            assert len(part)==g["n"]
            for key,val in g.items():
                if key.endswith("_mm") or key=="latent_rms":
                    assert isclose(val,fsum(z[key] for z in part)/len(part),abs_tol=1e-8)
                if key.endswith("_positive"):
                    assert val==sum(z[key[:-9]+"_mm"]>0 for z in part)
        assert not by
    return version,load(p.parent/"events.json")[-1]["at"]


def publication(d,items):
    from publish105 import validate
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
    elif action=="release" and name==PAIR:
        run(ALL,True)
    else:
        raise ValueError("Expected receipt <id> or release v056_sweep106")
