"""Stage B engineering probes on the same 20 frozen A layouts. Right-hand pickup only."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import baseline62 as base
from baseline62 import digest,save

MASKS={"xyz":(0,3,0),"rot":(3,6,0),"fifth":(0,6,4),"pose":(0,6,0)}


def read(p):
    return json.loads(p.read_text())


def protocol(root,tag):
    kind=tag.split("_")[1]
    if kind not in MASKS or not tag.startswith("v055b_"):raise ValueError(tag)
    a=read(root/"logs/v055a_start.json")
    if base.protocol(root,"v055a")!=a:raise ValueError("A configuration drift")
    extra={f:digest(root/"src"/f) for f in ("release63.py","probe63.py","launch63.sh")}
    return dict(a,run=tag,anchors=a["batches"],batches=[tag+"_00",tag+"_01"],release=kind,
                extra=extra,scope="pre-guard right-hand pickup decoded pose, no change to jaws, limits or verifier")


def job(root,plan,i,seeds):
    j=base.job(root,plan["anchors"][i],seeds,"sort")
    return dict(j,release=plan["release"])


def apply(mask,out,active):
    x=out.copy()
    first,last,start=MASKS[mask]
    ix=(slice(start,5),slice(first+7,last+7))
    raw=[r for r in active if "normalized" in r]
    if len(raw)>1:raise RuntimeError("overlapping right-hand actors")
    if raw:
        r=raw[0]
        assert r["c"] in (0,2) and 0<=r["u"]<23
        r["before_release"]=x[:,7:].tolist()
        x[ix]=np.asarray(r["raw"])[start:,first:last]
        assert np.isfinite(x).all()
    return x


def run(env,policy,d,j,task):
    parent=base.frozen_controller()
    class Released(parent):
        def control(self,i,q,state,last,out,row,event,forced=None):
            # Only the designated decoded coordinates precede the normal Guard61
            # and common safety projector. Record removed corrections separately.
            released=apply(j["release"],out,row["active"])
            return super().control(i,q,state,last,released,row,event,forced)
    with patch.object(base,"frozen_controller",lambda:Released):
        base.run(env,policy,d,j,task)


def audit(root,spec):
    from auditbase62 import process,summarize
    batches=[]
    trials=[]
    changes=0
    for i,b in enumerate(spec["batches"]):
        p=root/"runs"/(b+"_sort")
        seeds=spec["seeds"][10*i:10*i+10]
        assert read(p/"config.json")["job"]==job(root,spec,i,seeds)
        a,rows,_=process(root,b,spec)
        with np.load(p/"state.npz") as new,np.load(root/"runs"/(spec["anchors"][i]+"_sort")/"state.npz") as old:
            for key in ("arm","objects","request","commands"):
                np.testing.assert_array_equal(new[key][:20],old[key][:20])
        f,l,t=MASKS[spec["release"]]
        for line in (p/"trace.jsonl").read_text().splitlines():
            v=json.loads(line)
            for r in v["meta"]["active"]:
                if "normalized" not in r:continue
                pre=np.asarray(r["before_release"])
                after=np.asarray(r["after_assist"])
                expected=pre.copy()
                expected[t:,f:l]=np.asarray(r["raw"])[t:,f:l]
                np.testing.assert_array_equal(after,expected)
                changes+=int((np.abs(after-pre)>1.e-6).sum())
        trials.extend(rows)
        batches.append(a)
    assert [r["seed"] for r in trials]==spec["seeds"]
    data={k:np.concatenate([v[k] for v in batches]) if k!="step" else batches[0][k] for k in batches[0]}
    report=summarize(data,trials)
    # Stage A intermediate reason bits conflate deliberate reinstatement with assist.
    # Use the actual pre-release trace and net output masks in B.
    def strip(d):
        if isinstance(d,dict):
            d.pop("reasons",None)
            for child in d.values():strip(child)
    strip(report)
    data.pop("override_reason")
    out=root/"runs"/(spec["run"]+"_report")
    out.mkdir()
    np.savez_compressed(out/"packets.npz",**data)
    save(out/"episodes.json",trials)
    save(out/"summary.json",dict(report,protocol=spec,reinstated=changes))
    print(spec["run"],report["passed"],report["strict"],changes,flush=True)


if __name__=="__main__":
    op,tag=sys.argv[1:]
    root=Path.cwd()
    spec=protocol(root,tag)
    target=root/"logs"/(tag+"_start.json")
    if op=="prepare":
        for a in spec["anchors"]:
            assert (root/"logs"/(a+"_capture.exit")).read_text().strip()=="0"
        save(target,spec)
    elif op=="audit":
        assert spec==read(target)
        audit(root,spec)
    else:raise ValueError(op)
