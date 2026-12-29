"""Frozen-policy single-target evaluation at the first alert per off layout.

Only branches sampled from the non-intervening group are eligible. This extra
diagnostic does not change any whole-task score or enter fitvalue60.
"""
from pathlib import Path
import sys
from collections import Counter
import numpy as np

from study60 import D,L,STEM,NEW,digest,publish,save
from sample60 import choices
from labels60 import score,read
from value60 import Value60
from actions60 import NAMES


def prepare():
    plan=read(L/(STEM+"_eval.json"))["jobs"]
    branches=[]
    assert not set(read(L/(STEM+"_design.json"))["train"])&set(NEW)
    for g,job in enumerate(sorted([e for e in plan if e["job"]["method"]=="off"],
                                  key=lambda e:e["job"]["anchor"])):
        src=job["name"]
        assert (L/(src+".exit")).read_text().strip()=="0"
        folder=D/src
        assert read(folder/"config.json")["job"]==job["job"]
        rows=[a[0] if a else None for a in choices(folder)]
        assert all((not r) or (r["alert"] and r["seed"] in NEW) for r in rows)
        files=["config.json","state.npz","trace.jsonl"]
        for q in sorted({v["q"] for v in rows if v}):
            files.extend([f"fork_{q}.npz",f"code_{q}.npz"])
        branches.append((g,13,dict(mode="sort",op="branches",parent=src,rank=0,
                      seeds=job["job"]["seeds"],split="heldout",cases=rows,
                      hashes={f:digest(folder/f) for f in files})))
    assert len(branches)==4
    publish("heldout",branches)
    publish("stop",[(g,14,dict(mode="stop")) for g in range(4)])


def evaluate(root):
    plan=read(L/(STEM+"_eval.json"))["jobs"]
    branches=read(L/(STEM+"_heldout.json"))["jobs"]
    examples=[r for b in branches for r in score(b["name"])]
    assert len(examples)==len({r["seed"] for r in examples})
    assert all(r["split"]=="heldout" and r["alert"] and r["seed"] in NEW for r in examples)
    policies={}
    for key in ("intact","obs"):
        job=next(e["job"] for e in plan if e["job"]["method"]==key)
        assert digest(job["weight"])==job["value_sha"]
        policies[key]=Value60(job["weight"])
    records=[]
    for e in examples:
        predictions={k:model.predict(e["x"],e["actor"]) for k,model in policies.items()}
        choices={k:k0 for k0,k in enumerate(NAMES)}
        choices.update(fixed=1 if e["label"]=="dip" else 2,
                       hindsight=int(np.argmax(np.array(e["success"])-.10*np.array(e["cost"])/180.)))
        choices.update({k:v["action"] for k,v in predictions.items()})
        records.append(dict(**{k:v for k,v in e.items() if k not in ("x","actor")},predictions=predictions,choices=choices))
    results={}
    for mode in (*NAMES,"fixed","obs","intact","hindsight"):
        actions=[e["choices"][mode] for e in records]
        wins=[e["success"][a] for a,e in zip(actions,records)]
        cost=[e["cost"][a] for a,e in zip(actions,records)]
        results[mode]=dict(passed=sum(wins),count=len(wins),cost=float(np.mean(cost)) if cost else None,
                           actions=Counter(NAMES[a] for a in actions))
        if mode in policies and records:
            prob=np.array([e["predictions"][mode]["prob"] for e in records])
            pred=np.array([e["predictions"][mode]["cost"] for e in records])
            results[mode].update(brier=float(np.mean((prob-np.array([e["success"] for e in records]))**2)),
                                 mae=float(np.mean(abs(pred-np.array([e["cost"] for e in records])))))
    save(root/"heldout.json",dict(results=results,records=records))
    print(results)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:evaluate(Path(sys.argv[1]))
