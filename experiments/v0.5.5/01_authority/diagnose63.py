"""Descriptive V0.5.5 checks. Run only after the frozen primary analysis."""
import json

import numpy as np
import torch

from actor62 import INPUTS, Motion
from fit62 import DEST, SEEDS, WEIGHTS, tensors
import windows62 as W
from triplet62 import sha


def roundtrip(d, norm):
    y=d["action"]*norm["astd"]+norm["am"]
    decoded=W.decode(d["s0"],y)
    errors=W.encode(d["raw"],decoded).reshape(-1,2,7)
    return dict(max_position_mm=float(np.linalg.norm(errors[...,:3],axis=-1).max()*1000),
                max_angle_deg=float(np.rad2deg(np.linalg.norm(errors[...,3:6],axis=-1)).max()),
                max_jaw=float(np.abs(errors[...,6]-d["raw"].reshape(-1,2,7)[...,6]).max()),
                tracking_max_std=float(np.abs(d["tracking"]).max()))


def shifts(d):
    # Choose a causal earlier window on the SAME root, without using target values.
    old=np.maximum(0,np.arange(len(d["t"]))-4)
    ok=(d["ep"]==d["ep"][old]) & (d["task"]==d["task"][old]) & (d["t"]-d["t"][old]==20)
    return np.where(ok,old,np.arange(len(old))),ok


def rotation(a):
    # Permute in the same task for the training-only Forward predictor.
    p=np.empty(len(a),np.int64)
    for task in np.unique(a):
        idx=np.flatnonzero(a==task)
        p[idx]=np.roll(idx,len(idx)//2)
    return p


@torch.no_grad()
def probe(group,seed,d,norm):
    key=f"{group}_{seed}"
    source=WEIGHTS/(key+".pt")
    rec=json.loads((DEST/key/"result.json").read_text())
    assert sha(source)==rec["weights"]
    net=Motion()
    net.load_state_dict(torch.load(source,weights_only=True,map_location="cpu"))
    net.cuda().eval()
    old,ok=shifts(d)
    x=tensors(d,INPUTS)
    vals=tensors(d,("future_dino","future_state","action"))
    n=len(old)
    perm=rotation(d["task"])
    records=[]
    for start in range(0,n,256):
        i=slice(start,start+256)
        inp={k:v[i] for k,v in x.items()}
        pred,_,z,_=net(**inp)
        # Current observations and task unchanged. Deliberately stale past inputs.
        stale={k:v.clone() for k,v in inp.items()}
        for k in ("history","prev_action","tracking"):
            stale[k]=x[k][old[i]]
        for k in ("state_seq","dino_seq"):
            stale[k][:,:-1]=x[k][old[i],:-1]
        alter=net(**stale)[0]
        other=net(**dict(inp,task=(inp["task"]+1)%3))[0]
        # Actual future inputs are isolated in this diagnostic scorer.
        f=net.encoder.norm(net.encoder.single(vals["future_dino"][i],vals["future_state"][i]))
        act=net.control.predict(z[:,None],vals["action"][i,None])[:,0]
        shuffle=net.control.predict(z[:,None],vals["action"][perm[i],None])[:,0]
        records.append([v.cpu().numpy() for v in (pred,alter,other,*[
            (v-f).square().mean(1) for v in (z,act,shuffle)])])
    pred,alter,other,copy,act,shuffle=map(np.concatenate,zip(*records))
    archived=np.load(DEST/key/"prediction.npz")["pred"]
    np.testing.assert_allclose(pred,archived,rtol=1.e-4,atol=1.e-5)
    def position(x):
        return W.decode(d["s0"],x*norm["astd"]+norm["am"]).reshape(n,5,2,7)[...,:3]
    ref=d["raw"].reshape(n,5,2,7)[...,:3]
    def mm(a,b):
        return 1000.*np.linalg.norm(a-b,axis=-1).mean((1,2))
    px=position(pred)
    out=[]
    for t in range(3):
        task=d["task"]==t
        eligible=task & ok
        out.append(dict(task=t,n=int(task.sum()),eligible=int(eligible.sum()),
            correct_mm=float(mm(px,ref)[eligible].mean()),
            stale_mm=float(mm(position(alter),ref)[eligible].mean()),
            task_shift_mm=float(mm(px,position(other))[task].mean()),
            copy=float(copy[task].mean()),forward=float(act[task].mean()),
            shuffled=float(shuffle[task].mean())))
    return out


if __name__=="__main__":
    d,n=W.load("val")
    report=dict(roundtrip=roundtrip(d,n),scores={})
    for group in ("I00","I11"):
        for s in SEEDS:
            report["scores"][f"{group}_{s}"]=probe(group,s,d,n)
    with (DEST/"diagnostics.json").open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(report["roundtrip"])
