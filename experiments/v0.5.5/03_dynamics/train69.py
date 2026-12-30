"""Fit BC, matched ablations and a no-correction control after locking the pilot."""
from pathlib import Path
import sys
import numpy as np
import torch

import dataset69 as ds
from design65 import read,TAGS,PROJECT
from baseline62 import digest,save
from net65 import affine_fit
from fit65 import scores,evaluate
from pilot68 import initialization
from schedule68 import LOCK,LOG,PILOT,ROOT
from select68 import CHOICE,specification
from predict69 import compare
from dynamics69 import Dynamics,METHODS
from stats68 import TRAINING,CONTRASTS


PLAN=LOG/"v055g_fit.json"
OUT=ROOT/"v055g_fit"
WEIGHTS=PROJECT/"weights/v055g"
CODE=("control68.py","objects68.py","dataset69.py","extract68.py","dynamics69.py","predict69.py",
      "train69.py","deploy68.py","stats68.py","select68.py","pilot68.py","intact.py","fit65.py","net65.py",
      "screen69.py","score69.py","audit66.py","evidence66.py","assess67.py")


def design():
    assert specification()==read(CHOICE)
    select=read(PILOT/"results.json")
    assert select["selection"]==digest(CHOICE)
    stage=PROJECT/"weights/v055f/stage.pt"
    assert digest(stage)==read(PILOT/"stage.json")["sha"]
    return dict(pilot=digest(LOCK),selection=digest(PILOT/"results.json"),stage=digest(stage),
                data={p.name:digest(p) for p in sorted(ds.CACHE.glob("*.json"))},
                source={k:digest(PROJECT/"src"/k) for k in CODE},
                variant=select["variant"],steps=ds.STEPS,methods=list(METHODS),seeds=list(TRAINING),
                contrasts=[list(t) for t in CONTRASTS],primary="bridge",
                forward="latent+object except Blind",inverse="detached future images only",
                sampling=[ds.REGULAR,ds.CORRECT,ds.OTHER,ds.RISK],
                note="Clean uses the same outcomes and replaces correction imitation with regular samples")


def lock():
    spec=design()
    assert len(spec["data"])==24 and not PLAN.exists()
    assert all(digest(PROJECT/"src"/k)==v for k,v in read(LOCK)["source"].items())
    OUT.mkdir()
    WEIGHTS.mkdir()
    save(PLAN,spec)
    print(spec["variant"],digest(PLAN))


def build_prior(normal):
    take=normal["teach"].all((1,2))
    assert take.sum()==34
    return affine_fit({k:normal[k][take] for k in ("ids","goals","y")})


def setup(method,prior,seed,variant):
    torch.manual_seed(seed)
    m=Dynamics(variant,method)
    m.beta.copy_(torch.from_numpy(prior))
    m.stage.load_state_dict(torch.load(PROJECT/"weights/v055f/stage.pt",weights_only=True,map_location="cpu"))
    return m


def fit(net,data,draws,seed):
    opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(draws),eta_min=.000012)
    torch.manual_seed(100+seed)
    log=[]
    for i,ix in enumerate(torch.as_tensor(draws,device="cuda"),1):
        b={k:v[ix] for k,v in data.items()}
        # Identical observation noise and representation regularization streams.
        b["prev"]+=.008*torch.randn_like(b["prev"])
        b["robot"]+=.015*torch.randn_like(b["robot"])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,terms=net.objective(b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i==1 or i%100==0:
            log.append(dict(step=i,loss=float(loss.detach()),**{k:float(v) for k,v in terms.items()}))
    return log


def run(rank):
    spec=read(PLAN)
    assert spec==design()
    seed=TRAINING[rank]
    normal=ds.load(TAGS[:7],False)
    prior=build_prior(normal)
    d=ds.join(normal,ds.load(TAGS[:7],True))
    valid=ds.load(["dev"],False)
    altered=ds.load(["dev"],True)
    assert not set(d["seed"])&set(valid["seed"])
    assert not set(d["seed"])&set(altered["seed"])
    tr=ds.tensors(d)
    val=ds.tensors(valid)
    va=ds.tensors(altered)
    print(ds.report(d),flush=True)
    for method in METHODS:
        if method=="Clean" and rank!=0:continue
        key=f"{method}_{seed}"
        dst=OUT/(key+".json")
        if dst.exists():
            record=read(dst)
            assert record["plan"]==digest(PLAN) and record["sha"]==digest(WEIGHTS/(key+".pt"))
            continue
        model=setup(method,prior,seed,spec["variant"]).cuda()
        init=initialization(model)
        draws,draw_sha=ds.indices(d,seed,corrections=method!="Clean")
        log=fit(model,tr,draws,seed)
        path=WEIGHTS/(key+".pt")
        with path.open("xb") as f:
            torch.save(model.state_dict(),f)
        del model
        net=Dynamics(spec["variant"],method)
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        net.cuda().eval()
        results={}
        for label,data,x in (("ordinary",valid,val),("challenge",altered,va)):
            pred=evaluate(net,x,data)
            a=scores(data,pred)
            if label=="challenge":
                mask=data["teach"]
                diff=(pred-data["y"]).reshape(-1,114,5,2,7).transpose(0,1,3,2,4)[mask]
                a["selected"]=len(diff)
                a["corrected_mm"]=float(np.linalg.norm(diff[...,:3],axis=-1).mean()*1000) if len(diff) else None
            if net.objects:
                a["forecasts"]=compare(net,data)
            results[label]=a
        save(dst,dict(method=method,seed=seed,variant=net.variant,init=init,sha=digest(path),
                      plan=digest(PLAN),draw=draw_sha,log=log,metrics=results))
        print(key,results["ordinary"]["xyz_mm"],results["challenge"]["corrected_mm"],flush=True)
        del net


def verify():
    assert read(PLAN)==design()
    summary={}
    for seed in TRAINING:
        aligned=set()
        for method in METHODS:
            if method=="Clean" and seed!=TRAINING[0]:continue
            key=f"{method}_{seed}"
            rec=read(OUT/(key+".json"))
            assert rec["plan"]==digest(PLAN) and rec["sha"]==digest(WEIGHTS/(key+".pt"))
            assert rec["seed"]==seed and rec["method"]==method
            if method!="Clean":aligned.add((rec["init"],rec["draw"]))
            summary[key]=rec
        assert len(aligned)==1
    assert len(summary)==25
    save(OUT/"summary.json",summary)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="lock":lock()
    elif mode=="verify":verify()
    else:run(int(mode))
