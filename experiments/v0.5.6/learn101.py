"""Single-fit registry for III. Reuse authentic C101, BC, Split and I00 weights for existing seeds."""
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
import fit92 as old
from train97 import gradients, check_data, key, STEPS
from net101 import LEGACY,AUX,create,sequence,restore,ds,step,options,audit_inverse
from protocol100 import (AUTH,FIT,FORK,SEEDS,MAIN,DEVGROUPS,ROOT,OLD,LEGACY as PREV,contract,
                         config,run_many,bounded,artifact,receipts,digest,load)
from functools import lru_cache

OUT=Path("runs")/FIT
WEIGHTS=Path("weights")/FIT
ALL=list(dict.fromkeys([(n,s) for s in SEEDS for n in MAIN]+[(n,SEEDS[0]) for n in DEVGROUPS]))


def source(n,s):
    assert (n,s) in ALL
    if s in SEEDS[:2]:
        if n=="C101":
            return OLD
        if n in LEGACY:
            return PREV
    return FIT


KEYS=[(n,s) for n,s in ALL if source(n,s)==FIT]
assert len(KEYS)==23 and len(ALL)==31


def path_for(n,s):
    return Path("weights")/source(n,s)/(key(n,s)+".pt")


@lru_cache(maxsize=2)
def prior(run):
    return artifact(run,"fit")


def record(n,s):
    k=key(n,s)
    if source(n,s)!=FIT:
        return prior(source(n,s))[k]
    return load(OUT/(k+".json"))


def design():
    paths=ds.inputs91()+receipts(FORK,"verify")+["src/test_net101.py","src/test_actor97.py"]
    paths+=[str(path_for(n,s)) for n,s in ALL if (n,s) not in KEYS]
    paths+=["src/shadow100.py","src/test_shadow100.py"]
    for n in ("C101","Full"):
        for s,run in ((3072,"v056_dev98"),(3073,FORK)):
            paths.append(f"weights/{OLD}/{n}_{s}.pt")
            paths.extend(f"runs/{run}_{n}_{s}_0/{f}" for f in ("state.npz","deployed.npz","config.json"))
    return contract(FIT,paths,dict(unit={},pilot={},fit=dict(gpu_seconds=config()["allocation"][FIT],
             updates=len(KEYS)*STEPS),evaluate={},verify={}),"Independent motion losses and next-observation channel removal",
        hypothesis="A purely visual inverse target removes the future proprioceptive shortcut. Mild demonstrated closure weighting may prevent premature release.",
        criterion="Identical initialization within architecture and seed. Same exposure and no crossover. Verify gradient and end-to-end deployment equivalence. No resampling.",
        all=[key(*k) for k in ALL],training=[key(*k) for k in KEYS],seeds=list(SEEDS),
        sources={key(n,s):source(n,s) for n,s in ALL},options={n:options(n) for n,s in ALL if n not in LEGACY},
        steps=STEPS,batch=16,draw="same 34 complete teaching roots, 600x16 windows, 7 transitions",
        optimizer="AdamW lr=.0005 wd=.001 clip=1. Final weights only, no search")


def train(rank):
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    (a,_,stats),beta=check_data()
    a={k:v.cuda() for k,v in a.items() if k in (*ds.INPUT,"y")}
    for n,s in KEYS[rank::4]:
        k=key(n,s)
        if n in LEGACY:
            pool=old.prepare("cuda")
            m,source,_,native=old.initialize(n,s,pool,"cuda")
            rec=old.train(m,source,n,s)
            save_model(k,n,s,m,pool[2],native,rec)
            del m,source,pool
            continue
        m=create(n,s,beta,stats).cuda()
        ix=old.draw(s)
        rec=dict(name=n,seed=s,draw=hashlib.sha256(ix.tobytes()).hexdigest(),init=old.sha(m),
                 actor=old.sha(m.core.intent_actor),params=sum(p.numel() for p in m.parameters()),logs=[])
        opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.001)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for i,rows in enumerate(ix,1):
            torch.manual_seed(s*10000+i)
            opt.zero_grad(set_to_none=True)
            loss,terms=m.objective(sequence(a,rows))
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            if i in (1,300,STEPS):
                rec["logs"].append(dict(step=i,gradients=gradients(m),terms={u:float(v.detach()) for u,v in terms.items()},
                    loss=float(loss.detach()),norm=float(norm),active=sum(p.numel() for p in m.parameters() if p.grad is not None)))
            opt.step()
        torch.cuda.synchronize()
        rec.update(seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1e6,after=old.sha(m.core.intent_actor))
        assert rec["after"]!=rec["actor"]
        save_model(k,n,s,m,beta,stats,rec)
        del opt,m

def save_model(k,n,s,m,beta,stats,rec):
    path=WEIGHTS/(k+".pt")
    with path.open("xb") as f:
        torch.save(dict(name=n,seed=s,beta=beta,stats=stats,model=m.state_dict()),f)
    rec.update(sha=digest(path),name=n,seed=s)
    with (OUT/(k+".json")).open("x") as f:
        json.dump(rec,f,allow_nan=False)
    print("trained",k,round(rec["seconds"],2),flush=True)


def fitted():
    rows={}
    for n,s in ALL:
        k=key(n,s)
        r=record(n,s)
        assert r["name"]==n and r["seed"]==s and digest(path_for(n,s))==r["sha"]
        assert hashlib.sha256(old.draw(s).tobytes()).hexdigest()==r["draw"]
        assert [j["step"] for j in r["logs"]]==[1,300,600]
        rows[k]=dict(r,source=source(n,s))
    for s in SEEDS:
        assert len({record(n,t)["init"] for n,t in ALL if t==s and n not in LEGACY})==1
    return rows


@torch.inference_mode()
def offline():
    (_,b,_),_=check_data()
    rows={}
    for n,s in ALL:
        k=key(n,s)
        m=restore(path_for(n,s))
        if n not in LEGACY:
            assert old.sha(m.core.intent_actor)==record(n,s)["after"]
        else:
            assert old.sha(old.actor(m))==record(n,s)["after"]
        commands=[]
        for j in range(0,1140,190):
            x={t:b[t].flatten(0,1)[j:j+190] for t in ds.INPUT}
            commands.append(step(m,x,None,"one")[0])
        y=torch.cat(commands).reshape_as(b["y"])
        err=y-b["y"]
        assert torch.isfinite(err).all()
        e=err.view(10,114,5,2,7)
        pos=e[...,:3].norm(dim=-1)*1000.
        rows[k]=dict(xyz_mm=float(pos.mean()),last_mm=float(pos[:,:,4].mean()),jaw=float(e[...,6].abs().mean()),
             by_root_mm=pos.mean((1,2,3)).tolist(),xy35=err[:,2,4,7:9].norm(dim=-1).mul(1000).tolist(),
             dz75=err[:,10,4,9].mul(1000).tolist(),grip85=y[:,12,4,13].tolist())
    return rows



def execute(stage,plan):
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_net101","test_actor97","test_shadow100"]],False)
        return dict(ok=True)
    if stage=="pilot":
        (a,b,stats),beta=check_data()
        sample=sequence(a,old.draw(SEEDS[0])[0])
        pilots={}
        inv={}
        for n in dict.fromkeys(k[0] for k in ALL if k[0] not in LEGACY):
            m=create(n,SEEDS[0],beta,stats)
            if n in ("C101","Vis","Stable"):
                inv[n]=audit_inverse(m,sample)
            loss,_=m.objective(sample)
            loss.backward()
            pilots[n]=gradients(m)
        for n in LEGACY:
            m=old.initialize(n,SEEDS[-1],old.prepare("cpu"),"cpu")[0]
            assert m.name==n
        import shadow100
        exact=shadow100.collect()
        return dict(inverse=inv,probes=pilots,shadow=exact,meta=artifact(PREV,"pilot")["meta"])
    if stage=="fit":
        OUT.mkdir()
        WEIGHTS.mkdir()
        bounded([[sys.executable,"-B","-u","src/learn101.py",str(i)] for i in range(4)])
        return fitted()
    fitted()
    scores=offline()
    if stage=="verify":
        assert load(OUT/"offline.json")==scores
    else:
        assert stage=="evaluate"
        with (OUT/"offline.json").open("x") as f:
            json.dump(scores,f,allow_nan=False)
    return scores


if __name__=="__main__":
    train(int(sys.argv[1]))
