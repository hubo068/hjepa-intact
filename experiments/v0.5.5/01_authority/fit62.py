"""Real demonstration pilot. Pair training seeds and exposure within each task."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import metrics62
import triplet62 as T
import windows62 as W
from actor62 import Motion,INPUTS,TARGETS

DEST=Path("runs/v055_offline")
WEIGHTS=Path("weights/v055_offline")
SEEDS=(6201,6202,6203)
SHARED=("bc","I00","I10","I01","I11")
EXTRA=("T1","T2","T3","MT2","MT4","single0","single1","single2","R1","end")
GROUPS=SHARED+EXTRA
JOBS=[(g,s) for s in SEEDS for g in SHARED]+[(g,SEEDS[0]) for g in EXTRA]
WARM=180
STEPS=420
PER_TASK=32


def categories(data):
    # Train sampling and descriptive counts ONLY. No labels fed to the actor.
    s=data["s0"].reshape(-1,2,7)
    v=data["raw"].reshape(-1,5,2,7)-s[:,None]
    delta=v[:,-1]
    jaws=np.abs(v[...,6]).max((1,2))
    height=delta[np.arange(len(s)),np.abs(delta[:,:,2]).argmax(1),2]
    motion=np.linalg.norm(v[...,:3],axis=-1).max((1,2))
    return np.select([jaws>=.5,height>=.01,height<=-.01,motion>=.01],[0,1,2,3],default=4)


def draws(data,seed):
    # A separate stream per task makes the per-task draw sequence identical
    # in joint and individual runs. Sample a root, then a within-root instant.
    category=categories(data)
    streams=[]
    for task in sorted(set(data["task"])):
        keys,ns=np.unique(data["ep"][data["task"]==task],return_counts=True)
        indices=np.array([np.flatnonzero((data["task"]==task)&(data["ep"]==k))[0] for k in keys])
        for start,n,k in zip(indices,ns,keys):
            if not ((data["task"][start:start+n]==task)&(data["ep"][start:start+n]==k)).all():
                raise ValueError("discontinuous root")
        rng=np.random.default_rng(seed*4+int(task))
        chosen=rng.integers(len(keys),size=(WARM+STEPS,PER_TASK))
        take=np.empty_like(chosen)
        for j,(start,n) in enumerate(zip(indices,ns)):
            mask=chosen==j
            _,inv,cnt=np.unique(category[start:start+n],return_inverse=True,return_counts=True)
            prob=.5/n+.5/(len(cnt)*cnt[inv])
            take[mask]=start+rng.choice(n,size=int(mask.sum()),p=prob)
        streams.append(take)
    return np.concatenate(streams,axis=1)


def tensors(data,keys):
    return {k:torch.as_tensor(data[k],device="cuda") for k in keys}


def train(net,x,ix,fw,inv):
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.00015,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(ix),eta_min=.000025)
    net.train()
    log=[]
    for step,idx in enumerate(torch.as_tensor(ix,device="cuda"),1):
        opt.zero_grad(set_to_none=True)
        b={k:v[idx] for k,v in x.items()}
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,parts=net.objective(b,fw,inv)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step==1 or step%60==0 or step==len(ix):
            log.append(dict(step=step,loss=float(loss.detach()),**{k:float(v) for k,v in parts.items()}))
    return log


@torch.no_grad()
def validation(net,data,norm):
    net.eval()
    x=tensors(data,INPUTS)
    out=[]
    for i in range(0,len(data["t"]),256):
        out.append(net(**{k:v[i:i+256] for k,v in x.items()})[0].cpu().numpy())
    pred=np.concatenate(out)
    if net.kind=="end":
        assert norm["rep"]=="R2"
        # Linear interpolation in R2 gives the shortest rotation arc for
        # endpoints inside the principal ball. Only the measured origin enters.
        start=metrics62.hold(data,norm)
        pred=start+(pred-start)*(np.arange(1,6)/5)[None,:,None]
    if not np.isfinite(pred).all():raise ValueError("invalid prediction")
    return metrics62.scores(data,norm,pred),pred


def run(group,seed):
    task=int(group[-1]) if group.startswith("single") else None
    key=f"{group}_{seed}"
    start=time.monotonic()
    rep="R1" if group=="R1" else "R2"
    kind={"MT2":"separate","MT4":"adapt","bc":"bc","end":"end"}.get(group,"shared")
    torch.manual_seed(seed)
    net=Motion(kind).cuda()
    d,norm=W.load("dev",task,rep=rep)
    ix=draws(d,seed)
    x=tensors(d,INPUTS+TARGETS)
    target=WEIGHTS/(key+".pt")
    dest=DEST/key
    if target.exists():raise FileExistsError(target)
    dest.mkdir(parents=True)
    WEIGHTS.mkdir(exist_ok=True)
    torch.manual_seed(seed+100)
    common=kind=="shared" and task is None and rep=="R2"
    warm=WEIGHTS/f"init_{seed}.pt"
    batch_sha=hashlib.sha256(ix.tobytes()).hexdigest()
    if common and group!="I00":
        saved=torch.load(warm,map_location="cpu",weights_only=True)
        if saved["draws"]!=batch_sha or saved["data"]!=T.sha(T.CACHE/"complete.json"):
            raise ValueError("different warm-up conditions")
        net.load_state_dict(saved["state"])
        trace=saved["trace"]
    else:
        trace=train(net,x,ix[:WARM],False,False)
        if common:
            with warm.open("xb") as f:
                torch.save(dict(state=net.state_dict(),trace=trace,draws=batch_sha,
                                data=T.sha(T.CACHE/"complete.json")),f)
    ch=hashlib.sha256()
    for p in net.control.actor.parameters():ch.update(p.detach().cpu().numpy().tobytes())
    stage={"T1":1,"T2":2,"T3":3}.get(group,4)
    net.stage(stage)
    fw=group not in ("end","bc","I00","I01")
    inv=group not in ("end","bc","I00","I10")
    torch.manual_seed(seed+200)
    trace2=train(net,x,ix[WARM:],fw,inv)
    torch.save(net.state_dict(),target)
    chk=Motion(kind)
    chk.load_state_dict(torch.load(target,map_location="cpu",weights_only=True))
    val,nv=W.load("val",task,rep=rep)
    if not all(np.array_equal(norm[k],nv[k]) for k in norm):raise ValueError("normalization drift")
    rows,pred=validation(chk.cuda(),val,norm)
    np.savez_compressed(dest/"prediction.npz",task=val["task"],ep=val["ep"],t=val["t"],pred=pred)
    hold=metrics62.scores(val,norm,metrics62.hold(val,norm))
    result=dict(group=group,seed=seed,task=task,rep=rep,kind=kind,stage=stage,
                counts=np.bincount(categories(d),minlength=5).tolist(),
                sampled=np.bincount(categories(d)[ix].flatten(),minlength=5).tolist(),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                cache=T.sha(T.CACHE/"complete.json"),weights=T.sha(target),init=T.sha(warm) if common else None,
                pred=T.sha(dest/"prediction.npz"),draws=hashlib.sha256(ix.tobytes()).hexdigest(),
                pre_actor=ch.hexdigest(),fw=fw,inv=inv,warm=trace,trace=trace2,
                updates=len(ix),batch=ix.shape[1],elapsed_s=time.monotonic()-start,rows=rows,hold=hold)
    with (dest/"result.json").open("x") as f:json.dump(result,f,allow_nan=False,indent=1)
    print(key,len(rows),round(result["elapsed_s"],2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=GROUPS)
    parser.add_argument("seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    run(args.group,args.seed)
