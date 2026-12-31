"""Single preregistered optimization of each H0/adapter. Never update C101."""
import hashlib
import json
import sys
import time
from pathlib import Path
import torch
import fit92
import train97
import actor97
import robotdata91 as ds
from goal107 import Goal107,GROUPS
from protocol107 import (SEEDS,ROOT,FIT,BASE,PREV,config,contract,receipts,artifact,digest,
                         load,run_many,bounded,DG)
from policy107 import key,basepath,load_actor

OUT=ROOT/"runs"/FIT
WEIGHTS=ROOT/"weights"/FIT
KEYS=[(g,s) for s in SEEDS for g in GROUPS]
MODULES=("h0","adapter","relation")
STEPS=600


def design():
    files=ds.inputs91()+["src/"+f+".py" for f in
        ("test_adapter106","test_goal107","test_sweep106","test_robotdata91","test_actor97","test_policy107")]
    files+=receipts("v056_sweep106","verify")+receipts("v056_goal105","verify")
    return contract(FIT,files,dict(unit={},pilot={},fit=dict(gpu_seconds=config()["allocation"][FIT],
          updates=len(KEYS)*STEPS),evaluate={},verify={}),"Are relation and executable goal targets useful to a fixed Actor?",
        hypothesis="At the same inputs and horizons, goals trained through the fixed Actor produce more accurate and effective actions.",
        criterion="Verify six frozen C101 subpaths by checksum and absent gradients. Eight unique fits, matched initialization and window draw per seed, finite losses. Reload all final weights and reproduce offline predictions twice. No selection.",
        sample="34 original training demonstrations, 16 windows of 7 decisions per update. Full development playback on 10 roots.",
        steps=STEPS,training=[key(*pair) for pair in KEYS],seeds=list(SEEDS),
        loss="G3=15-step latent + .1 direction. G4 adds +5 and joint skill boundary slots to the mean. G5 adds .5 object/hand/holding. G6 adds .2 action SmoothL1 through frozen C101. Every group uses slot 15 at test.",
        optimizer="AdamW lr=5e-4 wd=.001 clip=1 fp32, same draws as C101, no weight selection, no pretraining of H0.")


def fresh(g,s):
    assert digest(basepath(s))==artifact(BASE,"fit")[key("C101",s)]["sha"]
    core=actor97.restore(basepath(s))
    assert core.name=="C101"
    torch.manual_seed(s)
    return Goal107(core,g).train()


def grad(module):
    values=[p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(values).norm()) if values else 0.


def signature(m):
    return {n:fit92.sha(getattr(m,n)) for n in MODULES+("base",)}


def audit(m):
    g={n:grad(getattr(m,n)) for n in MODULES}
    assert not m.base.training and all(p.grad is None and not p.requires_grad for p in m.base.parameters())
    assert g["h0"]>0 and g["adapter"]>0 and (g["relation"]>0)==(m.name in ("G5","G6"))
    return g


def pilot(train):
    results={}
    for g in GROUPS:
        m=fresh(g,SEEDS[0])
        loss,terms=m.objective(train,fit92.draw(SEEDS[0])[0])
        item=dict(init=signature(m),values={k:v.item() for k,v in terms.items()})
        if g in ("G5","G6"):
            for k in (("relation","execute") if g=="G6" else ("relation",)):
                for n in ("h0","adapter"):
                    gg=torch.autograd.grad(terms[k],list(getattr(m,n).parameters()),allow_unused=True,retain_graph=True)
                    value=float(torch.stack([v.norm() for v in gg if v is not None]).norm())
                    assert value>0
                    item[k+"_"+n]=value
        loss.backward()
        item["grad"]=audit(m)
        results[g]=item
    assert all(v["init"]==results["G3"]["init"] for v in results.values())
    return results


def train(rank):
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    (a,_,_),_=train97.check_data()
    a={k:v.cuda() for k,v in a.items() if k in (*ds.INPUT,"y","teach","object_future","object_hold","object_valid")}
    for g,s in KEYS[rank::4]:
        tag=key(g,s)
        m=fresh(g,s).cuda()
        init=signature(m)
        params=[v for v in m.parameters() if v.requires_grad]
        opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.001)
        ix=fit92.draw(s)
        assert ix.shape==(STEPS,16,2)
        rec=dict(name=g,seed=s,source=FIT,base_sha=digest(basepath(s)),init=init,
              draw=hashlib.sha256(ix.tobytes()).hexdigest(),params=sum(p.numel() for p in m.parameters()),
              learned=sum(p.numel() for p in params),logs=[])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        totals={}
        for i,rows in enumerate(ix,1):
            opt.zero_grad(set_to_none=True)
            loss,terms=m.objective(a,rows)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            for k,v in terms.items():
                if k.startswith("n"):totals[k]=totals.get(k,0)+v.detach()
            if i in (1,300,600):
                rec["logs"].append(dict(step=i,grad=audit(m),terms={k:v.item() for k,v in terms.items()},
                                        loss=loss.item(),norm=float(norm)))
                print(tag,i,loss.item(),flush=True)
            opt.step()
        torch.cuda.synchronize()
        rec.update(seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1e6,
                   after=signature(m),valid={k:v.item() for k,v in totals.items()})
        assert rec["after"]["base"]==init["base"]
        for n in MODULES:
            assert (rec["after"][n]!=init[n])==(n!="relation" or g in ("G5","G6"))
        path=WEIGHTS/(tag+".pt")
        with path.open("xb") as f:
            torch.save(dict(name=g,seed=s,source=rec["base_sha"],
                       **{n:getattr(m,n).state_dict() for n in MODULES}),f)
        rec["sha"]=digest(path)
        with (OUT/(tag+".json")).open("x") as f:json.dump(rec,f,allow_nan=False)
        del opt,m,params


def fitted():
    records={}
    for s in SEEDS:
        tag=key("C101",s)
        base=artifact(BASE,"fit")[tag]
        assert digest(basepath(s))==base["sha"]
        records[tag]=dict(base,source=BASE)
        for g in GROUPS:
            k=key(g,s)
            r=load(OUT/(k+".json"))
            assert r["name"]==g and r["seed"]==s and r["draw"]==base["draw"]
            assert r["base_sha"]==base["sha"] and digest(WEIGHTS/(k+".pt"))==r["sha"]
            assert r["init"]["base"]==r["after"]["base"]
            assert [j["step"] for j in r["logs"]]==[1,300,600]
            records[k]=r
            assert records[key("G3",s)]["init"]==r["init"]
    return records


@torch.inference_mode()
def offline(records):
    from sweep106 import evaluate
    (_,b,_),_=train97.check_data()
    obs={k:b[k] for k in ds.INPUT}
    x={k:v.flatten(0,1) for k,v in obs.items()}
    rows={}
    for s in SEEDS:
        for g in DG+("G6Half","G6Zero"):
            tag=key(g,s)
            w=records[tag]
            m=load_actor(dict(policy=g,training=s,key=tag,dir=w["source"],weights=w["sha"]))
            if g!="C101":assert signature(m)==w["after"]
            y,ref,mu=m.predict_packet(x)
            state=m.state(x)
            goal=m.target(state,x)
            core=m.core if g=="C101" else m.base.core
            prev=core.action_encoder(x["prev"].flatten(-2)[:,None])[:,0]
            replay=core.intent_actor.action_mean
            def metric(cmd):
                er=(cmd-b["y"].flatten(0,1)).reshape(10,114,5,2,7)
                pos=er[...,:3].norm(dim=-1)*1000.
                return dict(mm=pos.mean().item(),last=pos[:,:,4].mean().item(),jaw=er[...,6].abs().mean().item(),
                            by_root=pos.mean((1,2,3)).tolist())
            def replace(goal):
                return metric(ref+replay(state,goal-state,prev).reshape_as(ref)*m.norm_std+m.norm_mean)
            values=metric(y)
            if g=="C101":assert abs(values["mm"]-artifact(BASE,"verify")[tag]["xyz_mm"])<1.e-5
            assert torch.isfinite(y).all() and torch.allclose(mu,replay(state,goal-state,prev))
            rms=(goal.unflatten(0,(10,114))[:,:-3]-state.unflatten(0,(10,114))[:,3:]).square().mean().sqrt()
            rec=dict(pred=values,rmse=float(rms),copy=replace(state),roll=replace(goal.roll(114,0)),
                     ref=metric(ref),ref_rms=float((ref-y).square().mean().sqrt()))
            if g in DG:
                probe=evaluate(m,obs)
                rec.update(sweep=probe["groups"],counts=probe["counts"])
            rows[g+"_"+str(s)]=rec
    return rows


def execute(stage,plan):
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_adapter106","test_sweep106","test_goal107",
                  "test_robotdata91","test_actor97","test_policy107"]],False)
        return dict(tests=True)
    if stage=="pilot":
        (a,_,_),_=train97.check_data()
        return dict(probes=pilot(a),meta=artifact(PREV,"pilot")["meta"])
    if stage=="fit":
        OUT.mkdir()
        WEIGHTS.mkdir()
        bounded([[sys.executable,"-B","-u","src/fit107.py",str(i)] for i in range(4)])
        return fitted()
    results=offline(fitted())
    f=OUT/"offline.json"
    if stage=="verify":assert load(f)==results
    else:
        assert stage=="evaluate"
        with f.open("x") as stream:json.dump(results,stream,allow_nan=False)
    return results


if __name__=="__main__":train(int(sys.argv[1]))
