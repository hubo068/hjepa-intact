"""Matched same-data optimization. All new policies train before the first development episode."""
import json
import sys
import time
import hashlib
from pathlib import Path
import torch
import numpy as np
import fit92 as old
from actor97 import create,sequence,restore,ds,step,options,GROUPS,LEGACY
from protocol96 import ROOT,REPLAY,PREV,FIT,contract,run_many,SEEDS,artifact,receipts,digest,load

OUT=Path("runs")/FIT
WEIGHTS=Path("weights")/FIT
STEPS=old.STEPS
KEYS=[(n,s) for s in SEEDS for n in GROUPS]


def key(n,s):
    return f"{n}_{s}"


def design():
    from budget97 import AUTH,scope
    allocation=scope()['allocation']
    assert artifact(REPLAY,"verify")==artifact(REPLAY,"evaluate")
    paths=[AUTH]+ds.inputs91()+receipts(REPLAY,"evaluate","verify")+["src/test_actor97.py","src/test_stats96.py",
          "src/test_measure96.py","src/measure96.py","src/budget97.py"]
    paths.extend(f"weights/{PREV}/{key(n,s)}.pt" for s in SEEDS for n in LEGACY)
    return contract(FIT,paths,dict(unit={},pilot={},fit=dict(gpu_seconds=allocation[FIT],updates=len(KEYS)*STEPS),
       evaluate={},verify={}),"Separate loss, hand feedback and goal mismatch before dynamics attribution",
       hypothesis="Short horizon goal supervision and movement-weighted mean regression correct undertravel and late closure",
       criterion="All models trained once, identical actor initialization and exact old sample draw within seed, finite gradients. No deletion for poor scores.",
       seeds=list(SEEDS),groups=list(GROUPS),options={g:options(g) for g in GROUPS},budget_policy=scope(),
       steps=STEPS,batch=old.BATCH,action="one packet, 5x14, measured Hand25 except issued-origin development variants",
       goal="predict endpoint at +3 packets, goal imitation masks last two unavailable transitions; next-state supervision unchanged",
       optimizer="AdamW 5e-4 wd .001 fp32 clip 1. Same absolute issued history and measured-residual normalizer",
       sample="34 complete training roots. Five views of proprioception, three DINO cameras. Last two future states never inputs to policy.")


def check_data():
    data=old.prepare("cpu")
    assert data[3]==artifact(PREV,"pilot")["meta"]
    return data[0],data[2]


def gradients(m):
    parts=dict(actor=m.core.intent_actor,observation=m.observation,camera=m.camera,
               goal=m.goal,action=m.core.action_encoder,forward=m.core.predictor)
    out={}
    for k,module in parts.items():
        sq=[p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
        out[k]=float(torch.stack(sq).sum().sqrt()) if sq else 0.
        assert (out[k]>0)==(k!="forward" or m.opts["forward"]), (m.name,k,out[k])
    return out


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
        m=create(n,s,beta,stats).cuda()
        k=key(n,s)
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
        path=WEIGHTS/(k+".pt")
        with path.open("xb") as f:
            torch.save(dict(name=n,seed=s,beta=beta,stats=stats,model=m.state_dict()),f)
        rec["sha"]=digest(path)
        with (OUT/(k+".json")).open("x") as f:
            json.dump(rec,f,allow_nan=False)
        print("trained",k,round(rec["seconds"],2),flush=True)
        del opt,m


def fitted():
    before=artifact(PREV,"fit")
    rows={}
    for n,s in KEYS:
        k=key(n,s)
        r=load(OUT/(k+".json"))
        assert digest(WEIGHTS/(k+".pt"))==r["sha"] and (r["name"],r["seed"])==(n,s)
        assert r["draw"]==before[key("Hand",s)]["draw"] and r["actor"]==before[key("Hand",s)]["init"]
        assert [j["step"] for j in r["logs"]]==[1,300,600]
        rows[k]=r
    for s in SEEDS:
        assert len({rows[key(n,s)]["init"] for n in GROUPS})==1
        for n in LEGACY:
            k=key(n,s)
            assert before[k]["draw"]==before[key("Hand",s)]["draw"]
            assert digest(Path("weights")/PREV/(k+".pt"))==before[k]["sha"]
    return rows


@torch.inference_mode()
def offline():
    (_,b,_),_=check_data()
    rows={}
    for n,s in KEYS:
        k=key(n,s)
        m=restore(WEIGHTS/(k+".pt"))
        assert old.sha(m.core.intent_actor)==load(OUT/(k+".json"))["after"]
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
        run_many([[sys.executable,"-B","-m","unittest","test_actor97","test_stats96","test_measure96","test_robotdata91"]],False)
        return dict(checked=True)
    if stage=="pilot":
        (a,b,stats),beta=check_data()
        probes={}
        for n in GROUPS:
            m=create(n,SEEDS[0],beta,stats)
            loss,terms=m.objective(sequence(a,old.draw(SEEDS[0])[0]))
            loss.backward()
            probes[n]=gradients(m)
        return dict(gradients=probes,normalizer=artifact(PREV,"pilot")["meta"]["stats_sha256"])
    if stage=="fit":
        from budget97 import bounded
        OUT.mkdir()
        WEIGHTS.mkdir()
        bounded([[sys.executable,"-B","-u","src/train97.py",str(i)] for i in range(4)])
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
