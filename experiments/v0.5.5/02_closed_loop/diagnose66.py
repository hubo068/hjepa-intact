"""Probe causal inputs after training, before inspecting the paired screen results."""
from pathlib import Path
import numpy as np
import torch

import fit65 as F
from net65 import INPUT,Policy
from sensor65 import SPAN
from baseline62 import digest,save
from design65 import read


def diagnostics(train,dev):
    summary={}
    for name in (*F.TAGS[:7],"dev"):
        rows=read(F.CACHE/(name+".json"))["rows"]
        group="train" if name!="dev" else "dev"
        summary.setdefault(group,[]).extend(rows)
    out={}
    for split,rows in summary.items():
        stable=[r for r in rows if r["event"] and r["bridge"]]
        out[split]=dict(n=len(rows),kept=len(stable),source=[r["seed"] for r in rows],
           result={k:sum(r[k] for r in rows) for k in ("native","passed","strict","bridge","event","home")},
           pieces={c:{k:sum(r["pieces"][c][k] for r in rows)
                       for k in ("target","pickup","passed","bridge","event","empty","dip","slip","separated")}
                   for c in ("red","yellow","green")})
    assert out["train"]["kept"]==len(train["seed"])
    assert out["dev"]["n"]==len(dev["seed"])
    return out


@torch.inference_mode()
def perturb(key,d):
    group,s=key.split("_")
    source=F.WEIGHTS/(key+".pt")
    cfg=read(F.OUT/key/"result.json")
    assert digest(source)==cfg["model"]
    m=Policy(group)
    m.load_state_dict(torch.load(source,weights_only=True,map_location="cpu"))
    m.cuda().eval()
    with np.load(F.OUT/key/"dev.npz") as saved:
        ordinary=saved["pred"].reshape(-1,5,14)
    x=F.tensors(d)
    ids=x["ids"]
    u=(ids-1)%SPAN
    valid=ids>0
    def probe(mode):
        output=[]
        for i in range(0,len(ids),128):
            ix=slice(i,i+128)
            args={k:x[k][ix].clone() for k in INPUT}
            flag=valid[ix]
            if mode in ("block","paper"):
                args["goals"][...,1 if mode=="block" else 3]+=.01*flag
            elif mode=="skill":
                args["skills"]=torch.where(flag,args["skills"]%4+1,args["skills"])
            elif mode=="views":
                args["views"]=x["views"].roll(114,0)[ix]
            elif mode=="memory":
                args["prev"]=args["prev"][:,-1:].expand(-1,5,-1)
                args["robot"]=args["robot"][:,-1:].expand(-1,5,-1)
            output.append(m(**args)[0].cpu().numpy())
        return np.concatenate(output)
    pred=probe("unchanged")
    np.testing.assert_allclose(pred,ordinary,atol=1.e-5,rtol=1.e-4)
    def delta(k):
        return (probe(k)-pred).reshape(-1,5,2,7).transpose(0,2,1,3)
    pick=(valid&(u>=10)&(u<23)).cpu().numpy()
    place=(valid&(u>=32)&(u<39)).cpu().numpy()
    shift={}
    for kind in ("block","paper"):
        y=delta(kind)
        shift[kind]=dict(pick=float(y[pick][...,1].mean()*1000.),
                         place=float(y[place][...,1].mean()*1000.))
    for kind in ("skill","views","memory"):
        y=delta(kind)[valid.cpu().numpy()]
        shift[kind]=float(np.linalg.norm(y[...,:3],axis=-1).mean()*1000.)
    return shift


if __name__=="__main__":
    train=F.load(F.TAGS[:7],True)
    dev=F.load(["dev"],False)
    records=diagnostics(train,dev)
    keys=read(F.OUT/"summary.json")
    records["perturb"]={key:perturb(key,dev) for key in keys}
    save(F.OUT/"diagnose.json",records)
    print(records["train"]["result"],records["dev"]["result"],"checked",len(keys))
