"""Verify full command lineage and recompute physical outcomes from simulation."""
from collections import Counter
from unittest.mock import patch
import time
import sys
import numpy as np

from baseline62 import digest,save
from design65 import read,PROJECT
from schedule68 import ROOT,LOG,finished
from screen69 import PLAN,protocol
from select68 import CHOICE
from stats68 import analyze68, GROUPS
from assess67 import one
from evidence66 import evaluate as reproject
from audit66 import evaluate, totals
import audit66

DEST=ROOT/"v055g_report"


def primary(row,detail,checked):
    assert all(detail[k]==row[k] for k in ("bridge","event","native","passed","training","group","seed"))
    for c,p in row["pieces"].items():
        q=detail["colors"][c]
        h=checked["colors"][c]
        assert p["first_proof"]==q["proof"] and h["steady"]==q["steady"]
        p.update(steady=q["steady"],limit=q["limit"],goal_mm=h["goal_mm"],measured_mm=h["measured_mm"])
    row["continuous"]=row["event"] and row["bridge"] and all(p["steady"] for p in row["pieces"].values())
    row["reasons"]=checked["reasons"]
    return row


def batch(j,refs):
    name=j["run"]
    path=DEST/(name+".json")
    evidence=DEST/(name+"_check.json")
    if not path.exists():
        save(path,evaluate(j))
    record=read(path)
    if not evidence.exists():
        rr,err,first=one(j,record["rows"])
        with patch.object(audit66,"OUT",DEST):
            check=reproject(j,refs)
        rows=[primary(row,info,k) for row,info,k in zip(record["rows"],rr,check["rows"])]
        with np.load(ROOT/name/"deployed.npz") as f,np.load(ROOT/name/"decisions.npz") as d:
            np.testing.assert_allclose(d["correction"]+f["affine"],f["raw"],atol=1.e-6,rtol=0)
            ids=f["ids"]
            np.testing.assert_array_equal((ids-1)//54,(d["index"]-1)//54)
            phase=int(((ids>0)&(ids==d["index"])).sum())
            live=int((ids>0).sum())
        save(evidence,dict(native_diff=err,rows=rows,first=check["first"],hashes=check["files"],
                           file=digest(path),decisions=digest(ROOT/name/"decisions.npz"),live=live,phase=phase))
    result=read(evidence)
    return result


def cohort(rows):
    ans={}
    for g in sorted({r["group"] for r in rows}):
        a=[r for r in rows if r["group"]==g]
        p=[v for r in a for v in r["pieces"].values()]
        ans[g]=dict(n=len(a),**totals(a)[g],continuous=sum(r["continuous"] for r in a),
                    raised=sum(v["first_proof"] is not None for v in p),
                    limit=sum(v["limit"] is not None for v in p),near=sum(bool(r["near"]) for r in a),
                    edit_steps=sum(r["edit_steps"] for r in a),fifth=sum(r["edit_fifth"] for r in a),
                    minimum=min(r["min_mm"] for r in a),
                    **{k:sum(v[k] for v in p) for k in ("target","pickup","steady","slip","dip","empty")})
    return ans


def audit():
    DEST.mkdir(exist_ok=True)
    plan=read(PLAN)
    jobs=plan["jobs"]
    refs={}
    # Choose a deterministic reference even if other ranks are ahead.
    while True:
        waiting=0
        for j in jobs:
            ref=next(r for r in jobs if r["panel"]==j["panel"])
            if not (finished(j) and finished(ref)):
                waiting+=1
                continue
            if j["panel"] not in refs:
                from evidence66 import OBS
                with np.load(ROOT/ref["run"]/"deployed.npz") as f:
                    refs[j["panel"]]={k:f[k][:,0].astype(float) for k in OBS}
            if not (DEST/(j["run"]+"_check.json")).exists():
                batch(j,refs[j["panel"]])
                print("verified",j["run"],flush=True)
        if not waiting:
            break
        flag=LOG/"v055f_main_all.exit"
        if flag.exists() and flag.read_text().strip() not in ("","0"):
            raise RuntimeError("check launcher status before continuing")
        time.sleep(20)
    assert read(PLAN)==protocol()
    out=[]
    rows=[]
    latency=[]
    for job in jobs:
        name=job["run"]
        v=batch(job,refs[job["panel"]])
        p=DEST/(name+".json")
        x=read(p)
        assert digest(p)==v["file"]
        assert all(digest(ROOT/name/k)==h for k,h in {**v["hashes"],**x["source"]}.items())
        assert digest(ROOT/name/"decisions.npz")==v["decisions"]
        latency+=x["latency_ms"]
        out.append(v)
        rows.extend(v["rows"])
    assert len(rows)==1000
    main=[r for r in rows if r["group"] in GROUPS]
    planned=sum(read(CHOICE)["planned"],[])
    stats=analyze68(main,planned)
    extra=[r for r in rows if r["group"]=="Clean"]
    assert sorted(r["seed"] for r in extra)==sorted(planned)
    assert {r["training"] for r in extra}=={681}
    e=cohort(rows)
    mx={k:max(v["first"][k] for v in out) for k in out[0]["first"]}
    summary=dict(group=e,plan=digest(PLAN),first=mx,
                 latency_ms=np.quantile(latency,[.5,.95]).tolist(),
                 native_max=np.max([v["native_diff"] for v in out],axis=0).tolist())
    for key,value in (("rows",main),("clean",extra),("stats",stats),("summary",summary)):
        p=DEST/(key+".json")
        if not p.exists():
            save(p,value)
    print("completed",len(rows),mx,flush=True)


if __name__=="__main__":
    audit()
