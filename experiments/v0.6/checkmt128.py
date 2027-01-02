"""Independent CPU-only audit for the recorded task comparison and each Isaac episode."""
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
from science_delivery import digest, load, save

TASKS = ("sort_blocks","fruits_to_basket","buttons_contact")
SHORT = ("blocks","fruit","buttons")
SEEDS = (12801,12802)
GROUPS = ("MT1","MT2","MT3","MT4")


def check_numerical(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:
            check_numerical(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)


def fit_audit(c,out,files):
    import mt128
    assert __debug__
    spec = c["study"]
    val = out["verify"]
    log = out["fit"]["0"]
    assert spec["hashes"]=={k:files[k] for k in spec["inputs"]}
    assert all(files[k]==h for k,h in mt128.old.LOCKS.items())
    assert spec["roots"]==val["roots"] and log["manifest"]==val["manifest"]
    for t in SHORT:
        s=spec["roots"][t]
        assert len(set(s["48"]))==48 and len(set(s["6"]))==6 and len(set(s["val"]))==12
        assert set(s["6"])<=set(s["48"]) and set(s["48"]).isdisjoint(s["val"])
    assert out["evaluate"]==val and (val["updates"],val["jobs"])==(5400,38)
    assert len(log["models"])==38 and sum(r["updates"] for r in log["models"].values())==5400
    assert set(log["models"])==set(val["details"])
    for k,r in log["models"].items():
        assert r["seed"] in SEEDS and r["group"] in GROUPS
        assert r["sha"]==val["details"][k]["sha"]
        assert r["actor_before"]!=r["actor_after"] and all(math.isfinite(x) and x>0 for x in r["gradient"].values())
        assert set(val["details"][k]["scores"])==set(r["tasks"])
        for name,score in val["details"][k]["scores"].items():
            assert score["episodes"]==spec["roots"][name]["val"] and score["windows"]>0
            for metric in ("xyz_mm","end_mm","jaw","angle_deg"):
                assert len(score[metric])==12 and all(x>=0 and math.isfinite(x) for x in score[metric])
    def observed(task,stage):
        return np.asarray([val["details"][stage(seed)]["scores"][task]["xyz_mm"] for seed in SEEDS])
    def single(g,i,n,seed):
        return (f"{seed}_blocks" if i==0 else f"{seed}_{n}_MT1_{i}") if g=="MT1" else f"{seed}_{n}_{g}"
    tests={}
    signs=1-2*((np.arange(4096)[:,None]>>np.arange(12))&1)
    boot=np.random.default_rng(83003).integers(0,12,size=(20000,12))
    for n in (6,48):
        for group in GROUPS:
            panel=val["means"][str(n)][group]
            values=[]
            for i,t in enumerate(SHORT):
                x=observed(t,lambda seed:single(group,i,n,seed))
                values.append(float(x.mean()))
                check_numerical(panel[t]["seed_mm"],x.mean(1))
                check_numerical(panel[t]["xyz_mm"],x.mean())
                if group!="MT1":
                    a=x-observed(t,lambda seed:single("MT1",i,n,seed))
                    d=a.mean(0)
                    p=np.count_nonzero(np.abs(np.sum(d*signs,axis=1))>=abs(d.sum())-1e-12)/4096
                    tests[f"{n}_{group}-MT1_{t}"]=dict(p=p,ci=np.quantile(d[boot].mean(1),[.025,.975]),
                            seed_delta=a.mean(1),lower=(d<0).sum(),higher=(d>0).sum(),delta_mm=d.mean())
            check_numerical(panel["macro_mm"],np.mean(values))
            check_numerical(panel["worst_mm"],max(values))
        for regime in ("Sequential","Replay"):
            src=observed("blocks",lambda s:f"{s}_blocks").mean()
            mid={t:observed(t,lambda s:f"{s}_{n}_{regime}_mid").mean() for t in SHORT}
            final={t:observed(t,lambda s:f"{s}_{n}_{regime}").mean() for t in SHORT}
            check_numerical(val["continual"][f"{n}_{regime}"],dict(source_mm=src,mid_mm=mid,final_mm=final,
                    block_drift_mm=final["blocks"]-src,fruit_drift_mm=final["fruit"]-mid["fruit"],
                    block_on_buttons_mm=final["blocks"]-mid["blocks"]))
    ordered=sorted(tests.values(),key=lambda r:r["p"])
    for v,h in zip(ordered,np.maximum.accumulate([(18-i)*v["p"] for i,v in enumerate(ordered)])):
        v["holm"]=min(h,1.)
    check_numerical(val["tests"],tests)


def shards(d,name,metric,records,expected,p,version,items):
    folder=d/(name+"_"+metric)
    folder.mkdir()
    manifest,combined={},[]
    for b in records:
        lines=[]
        for row in b["rows"]:
            ident=f'{row["task"]}_{row["group"]}_{row["training"]}_{row["seed"]}'
            lines.append(json.dumps(dict(id=ident,run_id=name,input_sha256=version,status="ok",
                                        score=int(row[metric])))+"\n")
        target=folder/(b["job"]+".jsonl")
        target.write_text("".join(lines),encoding="utf8",newline="\n")
        manifest[target.name]=digest(target)
        combined.extend(lines)
    result=folder/"combined.jsonl"
    result.write_text("".join(combined),encoding="utf8",newline="\n")
    save(folder/"shards.json",dict(shards=manifest))
    config=folder/"input.json"
    save(config,dict(experiment=dict(run_id=name,input=os.path.relpath(p,folder),
              input_sha256=version,results=result.name,shards="shards.json",min_score=0,max_score=1,
              expected_ids=expected)))
    items.append((name+"_"+metric,"research",config))


def audit(d,name,c,out,p,version,items):
    if not __debug__:
        raise ValueError("Run verification with assertions enabled")
    frozen=load(p)
    files=frozen["files"]
    if name=="v06_mt128":
        return fit_audit(c,out,files)
    from review88 import result
    assert name in ("v06_mtdev128","v06_mtpair128")
    dev=name=="v06_mtdev128"
    stage="dev" if dev else "pair"
    groups=("MT3",) if dev else GROUPS
    jobs=c["jobs"]
    res=out["verify"]
    records=res["records"]
    assert len(records)==len(jobs)==3*len(groups)
    assert res["episodes"]==frozen["plan"]["budget"]["episodes"]==10*len(jobs)
    log=result("v06_mt128","fit")["0"]
    assert files["weights/v06_mt128/norm.json"]==log["norm"]
    assert files["weights/v06_mt128/fit.json"]==log["manifest"]
    assert set(res["summary"])==set(TASKS)
    covered=set()
    expected=[]
    poses={}
    for j,b in zip(jobs,records):
        task=j["task"]
        t=TASKS.index(task)
        group=j["policy"]
        assert group in groups and (task,group) not in covered
        covered.add((task,group))
        tag="12801_blocks" if t==0 and group=="MT1" else (
             f"12801_48_MT1_{t}" if group=="MT1" else "12801_48_"+group)
        assert j["key"]==tag and j["weights"]==log["models"][tag]["sha"]==files["weights/v06_mt128/"+tag+".pt"]
        assert j["training"]==12801 and j["norm"]==log["norm"] and j["task_id"]==t
        assert j["packets"]==118 and j["stage"]==stage and j["extend"] is True
        assert b["job"]==j["run"]==f"v06_mt128_{stage}_{t}_{group}"
        draw=random.Random(612800+t).sample(range(170000000+t*1000000,171000000+t*1000000),20)
        assert j["seeds"]==(draw[:10] if dev else draw[10:])
        assert len(b["rows"])==10 and len(b["latency_ms"])==3 and 0<=b["over_budget"]<=114
        assert all(math.isfinite(x) and x>=0 for x in b["latency_ms"])
        assert {"state.npz","network.npz","config.json","result.json","trace.jsonl"}<=set(b["source"])
        assert all(re.fullmatch("[0-9a-f]{64}",h) for h in b["source"].values())
        for seed,row in zip(j["seeds"],b["rows"]):
            assert (row["group"],row["training"],row["seed"],row["task"])==(group,12801,seed,task)
            expected.append(f"{task}_{group}_12801_{seed}")
            assert row["total"]==7980 and 0<=row["edits"]<=7980 and row["task_edits"]==0
            assert 0<=row["edit_fifth"]<=min(row["edits"],1596)
            assert (np.asarray(row["native_error"])<[.01,.001,.00001]).all()
            assert all(type(row[k]) is bool for k in
                       ("native","native_any","dropped","proxy","proxy_raw","home","near","native_agrees"))
            hit,drop=row["native_at"],row["drop_at"]
            assert all(v is None or (type(v) is int and 1<=v<=590) for v in (hit,drop))
            assert row["native_any"]==(hit is not None) and row["dropped"]==(drop is not None)
            assert row["native"]==(hit is not None and (drop is None or hit<drop))
            assert row["proxy"]==(row["proxy_raw"] and not row["dropped"])
            assert row["near"]==(row["min_mm"]<105.)
            assert not row["proxy_raw"] or row["home"]
            if t==0:
                assert row["strict"]==row["proxy"] and row["native_agrees"]
                assert not row["proxy"] or (row["stable"]==3 and all(row["transfers"].values()))
            elif t==1:
                assert row["strict"] is None and row["native_agrees"]
                assert row["proxy_raw"]==(row["home"] and all(o["pass_proxy"] for o in row["targets"].values())
                                       and not any(row["distractors"].values()))
            else:
                assert all(row[k] is None for k in ("order_ok","triggered","card","strict"))
                assert row["contact_all"]==(row["touched"]==3)
                assert row["proxy_raw"]==(row["home"] and row["contact_all"] and row["released"]
                                      and not row["overlap"] and not row["repeats"])
            poses.setdefault((task,seed),[]).append(row["settled"])
        summary=res["summary"][task][group]
        assert summary["n"]==10
        for k in ("native","native_any","dropped","proxy","proxy_raw","home","near","native_agrees","edits"):
            assert summary[k]==sum(r[k] for r in b["rows"])
        assert summary["fifth"]==sum(r["edit_fifth"] for r in b["rows"])
        check_numerical(summary["tracking_mm"],np.mean([r["tracking_mm"] for r in b["rows"]]))
    assert len(set(expected))==res["episodes"] and len(covered)==len(jobs)
    # Settled translation is descriptive. A common root does not ensure common dynamics.
    spread={}
    for (task,seed),states in poses.items():
        assert len(states)==len(groups)
        if states[0] and all(set(x)==set(states[0]) for x in states):
            shift=max(float(np.linalg.norm(np.subtract(a[k],b[k]))*1000)
                      for a in states for b in states for k in a)
        else:
            shift=None
        spread.setdefault(task,{})[str(seed)]=shift
    save(d/(name+"_settled_mm.json"),spread)
    for metric in ("native","proxy","near"):
        shards(d,name,metric,records,expected,p,version,items)
