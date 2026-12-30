"""Raw-receipt replay for learned progress and same-prefix route comparisons."""
from pathlib import Path
import json
import numpy as np
import torch
from net65 import INPUT
from baseline62 import digest
from design65 import PROJECT
from audit66 import evaluate
from assess67 import native_error
from pick51 import project
from live85 import load_actor,choose,Switch78,SPAN,Motion

MATCHES=(("FFF","FSF",160,"yellow"),("SSS","SFS",160,"yellow"),
         ("FFF","FFS",300,"green"),("SSS","SSF",300,"green"))


def source(job):
    return PROJECT/"runs"/job["run"]


def compare_prefix(left,right,step):
    """Never assume that identical seeds imply identical outcomes at dispatch."""
    assert left["anchor"]==right["anchor"] and left["seeds"]==right["seeds"]
    k=(step-20)//5
    delta={}
    for filename,fields in [
          ("state",("arm","objects","joints","joint_target","links","commands","request")),
          ("deployed",INPUT),("decisions",("unit","index","correction"))]:
        with np.load(source(left)/(filename+".npz")) as a,np.load(source(right)/(filename+".npz")) as b:
            for key in fields:
                if filename=="state":
                    x,y=[d[key][:step].swapaxes(0,1) for d in (a,b)]
                else:
                    size=k+int(filename=="deployed")
                    x,y=[d[key][:,:size] for d in (a,b)]
                delta[key]=np.abs(x.astype(float)-y.astype(float)).reshape(10,-1).max(-1)
    same=(np.stack(list(delta.values()))==0).all(0)
    return dict(step=step,exact=same.tolist(),maximum={k:float(d.max()) for k,d in delta.items()})


def flatten(x):
    return {k:torch.as_tensor(v.reshape(-1,*v.shape[2:]),dtype=torch.long
           if k in ("ids","skills") else torch.float) for k,v in x.items()}


@torch.inference_mode()
def audit(j):
    rec=evaluate(j)
    m=load_actor(j)
    d=source(j)
    with np.load(d/"deployed.npz") as z,np.load(d/"decisions.npz") as y,np.load(d/"state.npz") as st:
        x={k:z[k] for k in INPUT}
        b=flatten(x)
        saved,skill=y["index"],y["unit"]
        sent,decoded,raw,base=[z[k] for k in ("sent","decoded","raw","affine")]
        assert np.array_equal((saved-1)//SPAN,(x["ids"]-1)//SPAN)
        np.testing.assert_allclose(base+y["correction"],raw,atol=1.e-6,rtol=0.)
        e=native_error(z["native"],sent,st["links"][20:,:,0])
        assert all(a<b0 for a,b0 in zip(e,(.01,.001,.00001)))
        previous=st["commands"][19]
    prior=None
    # V055i's all-Switch archive predates per-colour routing. Only that
    # named historical condition uses the legacy all-on interpretation.
    route=j.get("route")
    if j["policy"]=="Switch" and j["dir"]=="v055i_screen":
        assert "switch" in j
        route="SSS"
    if route:
        assert digest(PROJECT/j["switch"])==j["switch_sha"]
        observer=Switch78(PROJECT/j["switch"])
        seq=[]
        for q in range(114):
            args=[torch.as_tensor(x[k][:,q]) for k in ("robot","prev","ids","goals")]
            ids=args[2]
            args[2]=torch.where(ids>0,(ids-1)//SPAN*SPAN+1,0)
            out=observer.update(*args)
            seq.append(choose(route,ids,(ids,torch.as_tensor(x["skills"][:,q])),out))
        p,u=[torch.stack(v,1) for v in zip(*seq)]
    elif isinstance(m,Motion):
        p,u,prior=m.condition84(**b)
    else:
        p,u=b["ids"],b["skills"]
    mismatches=[int((a.numpy().reshape(r.shape)!=r).sum()) for a,r in ((p,saved),(u,skill))]
    # CPU and GPU near-ties must be visible. Replay the tokens actually used.
    if not route and not getattr(m,"learned",False):
        assert mismatches==[0,0]
    b["ids"]=torch.as_tensor(saved.reshape(-1,2)).long()
    b["skills"]=torch.as_tensor(skill.reshape(-1,2)).long()
    if isinstance(m,Motion):
        values=m.issue(b["robot"],b["prev"],b["views"],b["ids"],b["skills"],b["goals"],prior)
    else:
        values=m(**b)
    produced=values[4] if j["policy"]=="Only25" else values[0]
    prediction=produced.numpy().reshape(raw.shape)
    np.testing.assert_allclose(prediction,raw,rtol=.0001,atol=.0001)
    np.testing.assert_allclose(values[4].numpy().reshape(base.shape),base,rtol=.00001,atol=.00001)
    used=(abs(raw-base)>1.e-6).reshape(-1,70).sum(0)
    if j["policy"]=="Only25":
        assert used.sum()==0
    else:
        assert min(used)>0
    records=[json.loads(line) for line in (d/"trace.jsonl").read_text().splitlines()]
    assert len(records)==1180
    for i in range(10):
        last=previous[i].copy()
        for q in range(114):
            action,flags=project(last,decoded[i,q])
            np.testing.assert_allclose(sent[i,q],action,atol=1.e-7,rtol=0)
            assert flags==records[10*(q+4)+i]["safe"]
            last=action[-1]
    stable=(x["ids"][:,1:]>0)&((x["ids"][:,1:]-1)//SPAN==(x["ids"][:,:-1]-1)//SPAN)
    goal_shift=np.linalg.norm(np.diff(x["goals"][...,:2],axis=1),axis=-1)
    rec.update(mismatch=mismatches,actor=float(np.max(abs(raw-prediction))),axes=int((used>0).sum()),
        native=e,progress_change=int((saved!=x["ids"]).sum()),skill_change=int((skill!=x["skills"]).sum()),
        refresh=int((goal_shift[stable]>.001).sum()),rollback=int((np.diff(skill,axis=1)[stable]<0).sum()))
    for k in ("trace.jsonl","decisions.npz"):
        rec["source"][k]=digest(d/k)
    return rec


def verify(jobs):
    torch.set_num_threads(2)
    records={}
    for j in jobs:
        records[j["policy"]]=audit(j)
        print("verified",j["run"],flush=True)
    indexed={j["policy"]:j for j in jobs}
    matched={}
    for a,b,t,color in MATCHES:
        m=compare_prefix(indexed[a],indexed[b],t)
        def counts(rows):
            return [r["pieces"][color]["passed"] for r in rows]
        pairs=list(zip(counts(records[a]["rows"]),counts(records[b]["rows"])))
        m.update(color=color,all_pairs=pairs,exact_pairs=[p for p,exact in zip(pairs,m["exact"]) if exact])
        matched[a+"-"+b]=m
    # Distinguish equality of observations at first dispatch from equality of
    # later histories. Only report discrepancies; never select favorable rows.
    first={}
    for j in jobs:
        with np.load(source(j)/"deployed.npz") as z:
            first[j["policy"]]={key:z[key][:,0].astype(float) for key in INPUT}
    ref=first["Ref25"]
    delta={g:{k:float(np.max(abs(v-ref[k]))) for k,v in data.items()} for g,data in first.items()}
    return dict(records=records,prefix=matched,first_max=delta)
