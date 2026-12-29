"""Retrospective motion proxies, never inputs to a policy or training sampler."""
from collections import Counter
import json
import numpy as np
import windows62 as W
import triplet62 as T
from fit62 import DEST,SEEDS

LABELS=("approach","descend","close","lift","carry","lower","release","withdraw","other")


def identify(data):
    """Label hand-windows of real block demonstrations, with crossed edges taking priority."""
    n=len(data["t"])
    ids=np.full((n,2),8)
    for ep in np.unique(data["ep"]):
        group=np.flatnonzero(data["ep"]==ep)
        for hand in range(2):
            prev=None
            last_open=-999
            for i in group:
                start=data["s0"][i].reshape(2,7)[hand]
                y=data["raw"][i].reshape(5,2,7)[:,hand]
                if prev is None:prev=start[6]>=.72
                event=None
                for g in y[:,6]:
                    if g>=.72 and not prev:
                        event=2
                        prev=True
                    if g<=.30 and prev:
                        event=6
                        prev=False
                        last_open=data["t"][i]
                if event is not None:
                    ids[i,hand]=event
                    continue
                dx,dy,dz=y[-1,:3]-start[:3]
                if prev:
                    if dz>=.01:ids[i,hand]=3
                    elif dz<=-.01:ids[i,hand]=5
                    elif np.hypot(dx,dy)>=.01:ids[i,hand]=4
                else:
                    if data["t"][i]-last_open<=20 and np.linalg.norm([dx,dy,dz])>=.01:
                        ids[i,hand]=7
                    elif dz<=-.01:ids[i,hand]=1
                    elif np.hypot(dx,dy)>=.01:ids[i,hand]=0
    return ids


def errors(d,norm,group,seed):
    with np.load(DEST/f"{group}_{seed}"/"prediction.npz") as f:
        ix=f["task"]==0
        for k in ("t","ep"):
            np.testing.assert_array_equal(f[k][ix],d[k])
        x=f["pred"][ix]*norm["astd"]+norm["am"]
    pose=W.decode(d["s0"],x)
    err=(pose-d["raw"]).reshape(len(x),5,2,7)
    return np.stack((np.linalg.norm(err[...,:3],axis=-1)*1000,np.abs(err[...,6])),axis=-1).mean(1)


if __name__=="__main__":
    out={}
    for p in ("dev","val"):
        d,n=W.load(p,task=0)
        ids=identify(d)
        out[p]={name:dict(left=int((ids[:,0]==i).sum()),right=int((ids[:,1]==i).sum()))
                for i,name in enumerate(LABELS)}
        assert sum(r["left"]+r["right"] for r in out[p].values())==len(d["t"])*2
    for g in ("bc","I00","I11"):
        err=np.mean([errors(d,n,g,s) for s in SEEDS],0)
        out[g]={name:err[ids==i].mean(0).tolist() if np.any(ids==i) else None
                for i,name in enumerate(LABELS)}
    with (DEST/"phases.json").open("x") as f:json.dump(out,f,indent=2,allow_nan=False)
    print(out['val'])
