"""Score held-out physical forecasts and pilot progress after all weights are frozen."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from baseline62 import digest,save
from design65 import PROJECT,read
from schedule68 import PILOT,ROOT,LOCK
from screen69 import PLAN
from dynamics69 import Dynamics
from train69 import WEIGHTS
from predict69 import compare,logged
from stats68 import TRAINING

OUTPUT=ROOT/"v055g_report"


def progress(job):
    d=ROOT/job["run"]
    with np.load(d/"deployed.npz") as z,np.load(d/"decisions.npz") as p:
        x=z["ids"]
        y=p["index"]
        active=x>0
        assert not ((x-1)//54!=(y-1)//54).any()
        live=active[:,1:]&active[:,:-1]&(np.diff(x,axis=1)==1)
        jump=np.diff(y,axis=1)[live]
        # Compare the 55th action before lift to the center of the block
        # immediately BEFORE dispatch. Invalid targets are recorded separately.
        goals=z["goals"]
        nr=int(np.sum(np.abs(z["raw"]-z["affine"])>1.e-6))
        rel=np.linalg.norm(p["correction"].reshape(-1,7)[:,:3],axis=1)
    cfg=read(d/"config.json")
    from motion64 import xyz,_tcp
    errors=[]
    with np.load(d/"state.npz") as z:
        arm=z["arm"]
        objects=z["objects"]
        for i in range(10):
            for c,color in enumerate(("red","yellow","green")):
                a=int(c!=1)
                if not active[i,28*c,a]:
                    continue
                h=arm[:,i,a*7:a*7+7]
                k=20+140*c
                center=xyz(objects[:,i,cfg["objects"].index(color+"_brick")],.020)[k-1]
                target=goals[i,28*c,a,:2]
                errors.append([np.linalg.norm(target-center[:2]),
                               np.linalg.norm(_tcp(h)[k+54,:2]-center[:2])])
    return dict(active=int(active.sum()),correct=int((x[active]==y[active]).sum()),
           steps=len(jump),stalled=int((jump==0).sum()),reverse=int((jump<0).sum()),skipped=int((jump>1).sum()),
           changed=nr,residual_mm=float(rel.mean()*1000),targets=len(errors),
           median_mm=(np.median(errors,axis=0)*1000).tolist() if errors else None)


def pilot():
    save(PILOT/"feedback.json",{j["policy"]:progress(j) for rank in read(LOCK)["ranks"] for j in rank[:3]})


def screen():
    jobs=read(PLAN)["jobs"]
    scores={}
    for group in ("Fwd","Split","Clean"):
        for seed in (TRAINING[:1] if group=="Clean" else TRAINING):
            js=sorted([j for j in jobs if j["policy"]==group and j["training"]==seed],key=lambda j:j["panel"])
            assert len(js)==4 and len(set(s for j in js for s in j["seeds"]))==40
            j=js[0]
            net=Dynamics(j["variant"],group)
            path=WEIGHTS/(j["key"]+".pt")
            assert all(digest(path)==k["weights"] for k in js)
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            net.cuda().eval()
            packets=[logged(k) for k in js]
            data={k:np.concatenate([v[k] for v,e in packets]) for k in packets[0][0]}
            physical=[e for v,ev in packets for e in ev]
            events=sum(len(steps) for e in physical for steps in e.values())
            results=compare(net,data)
            scores[j["key"]]=dict(forecasts=results,events=events,physical=physical)
            print(j["key"],events,results["normal"]["20"]["xyz_mm"],flush=True)
            del net
    save(OUTPUT/"forecasts.json",scores)


if __name__=="__main__":
    if sys.argv[1]=="pilot":pilot()
    elif sys.argv[1]=="screen":screen()
    else:raise ValueError(sys.argv[1])
