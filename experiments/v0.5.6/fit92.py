"""Matched fine-grained transitions from the same contiguous teaching windows."""
import os
import time
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from robot92 import (BATCH,STEPS,GROUPS,SEEDS,FIT,model92,restore92,ds,BRIDGE,
                     base92,stats92,key92,BASELINES)
from science_checks import digest,load

WEIGHTS=Path("weights")/FIT
OUT=Path("runs")/FIT


def draw(seed):
    rng=np.random.default_rng(seed+9241)
    return np.stack((rng.integers(34,size=(STEPS,BATCH)),rng.integers(107,size=(STEPS,BATCH))),-1)


def slots():
    return [(name,s) for s in SEEDS for name in GROUPS]


def prepare(device):
    a,b,beta,stats,meta=ds.load91("cpu")
    ca,cb=dict(a),dict(b)
    for x in (ca,cb):
        x["ref"]=base92(x,beta,"NoFeedback")
    alt=ds._moments(ca["y"],ca["ref"])
    for x in (ca,cb):
        ds._actions(x,alt)
    def move(x):
        return {k:v.to(device) for k,v in x.items()}
    from net65 import UNIT
    legacy=dict(stats,mean=torch.zeros(14),std=torch.tensor(UNIT*2))
    ua,ub=dict(a),dict(b)
    for x in (ua,ub):
        ds._actions(x,legacy)
    meta.update(risk=int(a["object_risk"].sum()),lost_at_risk=int(
        (a["object_lost"]*a["object_risk"]).sum()))
    return ((move(a),move(b),stats),(move(ca),move(cb),alt),beta,meta,(move(ua),move(ub),legacy))


def initialize(name,s,pool,device):
    a,b,stats=pool[4 if name=="LegacyUnit" else int(name=="NoFeedback")]
    m=model92(name,s,pool[2],stats).to(device)
    return m,a,b,stats


def sha(module):
    h=hashlib.sha256()
    for p in module.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def actor(m):
    if m.name in BRIDGE:
        return m.core.intent_actor
    return m.bc if m.name=="BC" else m.control.actor


def logs(m):
    if m.name in BRIDGE:
        parts=dict(actor=actor(m),encoder=m.observation,projector=m.core.projector,
                   goal=m.goal,action=m.core.action_encoder,forward=m.core.predictor)
        if hasattr(m,"local"):
            parts["reader"]=m.local
    else:
        parts=dict(actor=actor(m),encoder=m.fuse,goal=m.intent,action=m.control.action_encoder,
                   forward=m.control.layers,objects=m.outcome)
        if hasattr(m,"inverse"):
            parts["reader"]=m.inverse
    grads={k:float(torch.stack([p.grad.detach().float().square().sum() for p in v.parameters()
                   if p.grad is not None]).sum().sqrt()) if any(p.grad is not None for p in v.parameters())
                   else 0. for k,v in parts.items()}
    assert all(grads[k]>0 for k in ("actor","encoder","goal","action")),grads
    assert (grads["forward"]>0)==(m.name not in ("NoFwd","GoalOnly","I00","BC")),grads
    if "reader" in grads:
        assert (grads["reader"]>0)==(m.name in BRIDGE or m.inverse_term),grads
    if "objects" in grads:
        assert (grads["objects"]>0)==(m.name in ("Split","Fwd"))
    return grads


def update(m,seq,flat):
    if m.name in BRIDGE:
        return m.loss(seq)
    # Old 128-slot teacher mask covers all 16x7 slots. No padding,
    # clipping or truncated windows. Auxiliary masks are native.
    assert len(flat["teach"])==BATCH*7<=128 and flat["teach"].all()
    return m.objective(flat)


@torch.inference_mode()
def offline(m,b):
    m.eval()
    grip,last=[],[]
    refs=[]
    dev={k:v.reshape(-1,*v.shape[2:]) for k,v in b.items()}
    for i in range(0,1140,190):
        x={k:v[i:i+190] for k,v in dev.items()}
        if m.name in BASELINES:
            y,_,_,_,ref=m(**{k:x[k] for k in ds.INPUT})
        else:
            z=m.state(x)
            goal=m.target(z,x)
            hist=x["prev_absolute" if m.absolute else "history"].flatten(1)
            raw=m.core.intent_actor.action_mean(z,goal-z,m.core.action_encoder(hist[:,None])[:,0])
            ref=0*x["ref"] if m.absolute else x["ref"]
            y=ds.decode91(raw.reshape(-1,5,14),stats92(m),m.absolute)+ref
        if m.name!="Abs":
            torch.testing.assert_close(ref,x["ref"],rtol=1e-5,atol=2e-6)
        refs.append(y)
    y=torch.cat(refs).reshape(10,114,5,14)
    assert torch.isfinite(y).all()
    err=(y-b["y"]).reshape(10,114,5,2,7)
    xyz=err[...,:3].norm(dim=-1)*1000
    return dict(xyz_mm=float(xyz.mean()),last_mm=float(xyz[:,:,4].mean()),
          jaw=float(err[...,6].abs().mean()),by_root_mm=xyz.mean((1,2,3)).tolist())


def train(m,a,name,seed):
    params=list(m.parameters())
    ix=draw(seed)
    actor_before=sha(actor(m))
    stats=dict(draw=hashlib.sha256(ix.tobytes()).hexdigest(),init=actor_before,
       encoder_init=sha(m.observation if name in BRIDGE else m.fuse),
       parameters=sum(p.numel() for p in params),actor_parameters=sum(p.numel() for p in actor(m).parameters()),
       extra_parameters=sum(p.numel() for p in getattr(m,"local",getattr(m,"inverse",torch.nn.Identity())).parameters()),
       logs=[])
    torch.manual_seed(seed+8800)
    torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.001)
    torch.cuda.synchronize()
    start=time.perf_counter()
    for step,ij in enumerate(ix,1):
        # Reset the per-update stream so removing a dropout branch doesn't
        # change the next update's SIGReg random projection.
        torch.manual_seed(seed*10000+step)
        seq,flat=ds.window91(a,ij[:,0].copy(),ij[:,1].copy())
        opt.zero_grad(set_to_none=True)
        loss,terms=update(m,seq,flat)
        loss.backward()
        total=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if step in (1,STEPS//2,STEPS):
            stats["logs"].append(dict(step=step,loss=float(loss.detach()),
                terms={k:float(v.detach()) for k,v in terms.items()},gradients=logs(m),
                active=sum(p.numel() for p in params if p.grad is not None),norm=float(total)))
        opt.step()
    torch.cuda.synchronize()
    stats.update(seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1e6,after=sha(actor(m)))
    assert stats["after"]!=actor_before
    return stats


def fit(rank):
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    pool=prepare("cuda")
    assert pool[3]==load(OUT/"data.json")
    for name,s in slots()[rank::4]:
        key=key92(name,s)
        m,a,b,stats=initialize(name,s,pool,"cuda")
        rec=train(m,a,name,s)
        path=WEIGHTS/(key+".pt")
        with path.open("xb") as f:
            torch.save(dict(model=m.state_dict(),name=name,seed=s,beta=pool[2],stats=stats),f)
        rec.update(name=name,seed=s,sha=digest(path))
        with (OUT/(key+".json")).open("x") as f:
            json.dump(rec,f,allow_nan=False)
        print("trained",key,round(rec["seconds"],3),flush=True)
        del m


def fitted():
    result={}
    for name,s in slots():
        k=key92(name,s)
        path=WEIGHTS/(k+".pt")
        r=load(OUT/(k+".json"))
        assert r["sha"]==digest(path) and r["name"]==name and r["seed"]==s
        assert r["logs"][-1]["step"]==STEPS and r["draw"]==hashlib.sha256(draw(s).tobytes()).hexdigest()
        result[k]=r
    for seed in SEEDS:
        for cohort in (set(BRIDGE)-{"Matched"},set(BASELINES)-{"BC"}):
            assert len({result[key92(n,seed)]["init"] for n in cohort})==1
    return result


def evaluate():
    torch.set_num_threads(3)
    pool=prepare("cpu")
    assert pool[3]==load(OUT/"data.json")
    data={}
    for name,s in slots():
        k=key92(name,s)
        m=restore92(WEIGHTS/(k+".pt"),"cpu")
        assert sha(actor(m))==load(OUT/(k+".json"))["after"]
        data[k]=offline(m,pool[4 if name=="LegacyUnit" else int(name=="NoFeedback")][1])
        print("replay",k,flush=True)
    return data


if __name__=="__main__":
    fit(int(sys.argv[1]))
