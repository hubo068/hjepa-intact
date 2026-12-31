"""One fixed pass per seed and intervention. No evaluation-driven tuning."""
import hashlib,json,os,sys,time
import numpy as np
import torch
from torch.nn import functional as F
import train97,fit92
from policy112 import (NEW,Relative,ds,reference,center,teacher,load_actor,old_residual,key,basepath)
from protocol112 import (FIT,ROOT,BASE,PREV,G6,SEEDS,DG,REFERENCE,config,contract,artifact,
                         digest,load,bounded,run_many)
OUT=ROOT/"runs"/FIT
WEIGHTS=ROOT/"weights"/FIT
KEYS=[(g,s) for s in SEEDS for g in NEW]
STEPS=1200
BATCH=256


def design():
    files=ds.inputs91()+["src/"+f+".py" for f in ("test_policy112","test_robotdata91","test_policy107",
                                 "test_goal107","test_stats114","sweep106","test_sweep106")]
    return contract(FIT,files,dict(unit={},pilot={},fit=dict(gpu_seconds=config()["allocation"][FIT],
         updates=STEPS*len(KEYS)),evaluate={},verify={}),"Does physical G6 plus a matched spatial head correct underreach?",
         criterion="16 fixed fits. Every record has the original C101 and G6 content hash, frozen parameters, exact seed-wise head and draw identity, finite gradients, no test roots. Repeat offline evaluation after reload. Never select by score.",
         hypothesis="Jointly matching output normalization, relative feedback and learned separation costs may retain physical transfer at less reference. Directly attenuated G6 is the negative control.",
         training=[key(*k) for k in KEYS],seeds=list(SEEDS),steps=STEPS,batch=BATCH,
         grid=REFERENCE,sample="34 successful ordinary training layouts only, 114 decisions each. Uniform draws with replacement. 10 separate offline development roots.",
         loss="Frozen G6 residual in physical units plus a learned normalized correction. SmoothL1 + .15 local origin perturbation consistency. D adds .15 mean squared penetration of 140mm margin in units 20mm incl midpoints. No projection change.",
         factors="T12 uses 12.5% targets but 25% scale. N recomputes moments. R subtracts measured XY from both object inputs. D adds separation training only. Frozen G6 proposal, arm, phase, previous command and observed dispatch coordinates available to all heads.",
         optimizer="AdamW .003 to .0001 cosine, WD .001, clip 1. Final step. No teacher rollout or refinement.")


def history():
    a=artifact(G6,"fit")
    return {k:dict(a[k],source=d) for s in SEEDS for n,d in (("C101",BASE),("G6",G6)) for k in [key(n,s)]}


def flattened(data):
    return {k:data[k].flatten(0,1) for k in ds.INPUT}


def dataset(a,beta):
    x=flattened(a)
    assert tuple(a["y"].shape)==(34,114,5,14)
    y=a["y"].flatten(0,1)
    refs={alpha:reference(x,alpha,beta) for alpha in (0.,.125,.25)}
    torch.testing.assert_close(refs[.25],a["ref"].flatten(0,1))
    moments={alpha:ds._moments(y,ref) for alpha,ref in refs.items()}
    for alpha,r in refs.items():
        z=ds.normalize91(y-r,moments[alpha])
        torch.testing.assert_close(ds.decode91(z,moments[alpha])+r,y,atol=2.e-6,rtol=0.)
    return x,y,refs,moments


def prepare(data,s):
    x,y,refs,moments=data
    prior=teacher(s,history()[key("G6",s)]["sha"])
    for k in ("mean","std"):
        torch.testing.assert_close(getattr(prior,"norm_"+k),moments[.25][k])
    with torch.no_grad():
        fixed=torch.cat([old_residual(prior,{k:v[i:i+256] for k,v in x.items()})
                         for i in range(0,len(y),256)])
    return prior,dict(ids=x["ids"],skills=x["skills"],goals=x["goals"],hand=center(x),fixed=fixed,y=y)


def margin(cmd,hand):
    """Cost only during training, independent of deployment projection and scoring."""
    pos=cmd.reshape(-1,5,2,7)[...,:3]
    prior=torch.cat([hand[:,None,:,:3],pos[:,:-1]],dim=1)
    points=torch.cat((pos,(pos+prior)*.5),1)
    gap=(points[:,:,0]-points[:,:,1]).norm(dim=-1)
    return ((.140-gap).relu()/.020).square().mean()


def objective(m,b,noise):
    # Teacher labels are independent of the actor. Jitter probes local sensitivity
    # with the frozen G6 proposal held fixed. It is not a simulated recovery.
    h=b["hand"]
    pars=(b["ids"],b["skills"],b["goals"])
    y=b["y"]
    ref=b["ref"]
    scale=m.norm_std
    r=m.correction(*pars,h)
    target=(y-ref-m.norm_mean)/scale
    frozen=(b["fixed"]-m.norm_mean)/scale
    fit=F.smooth_l1_loss(frozen+r,target)
    jitter=m.correction(*pars,h+noise)
    diff=noise.reshape(-1,1,14)*(1.-REFERENCE[m.name])
    robust=F.smooth_l1_loss(frozen+jitter,target-diff/scale)
    pred=ref+(frozen+r)*scale+m.norm_mean
    safe=margin(pred,h)
    loss=fit+.15*robust+(.15*safe if m.name.startswith("D") else 0.)
    return loss,dict(fit=fit,robust=robust,margin=safe)


def draws(seed):
    gen=torch.Generator().manual_seed(11200+seed)
    ix=torch.randint(34*114,(STEPS,BATCH),generator=gen)
    std=torch.tensor([.006,.006,.006,.025,.025,.025,.025])
    noise=torch.randn((STEPS,BATCH,2,7),generator=gen)*std
    return ix,noise


def sample_hash(ix,noise):
    return hashlib.sha256(ix.numpy().tobytes()+noise.numpy().tobytes()).hexdigest()


def init(data,prior,g,s):
    alpha=.25 if g=="T12" else REFERENCE[g]
    torch.manual_seed(s+112)
    m=Relative(g,prior,data[3][alpha])
    return m.train()


def pilot(data):
    s=SEEDS[0]
    prior,b=prepare(data,s)
    _,_,refs,moments=data
    probes={}
    ix,noise=draws(s)
    for g in NEW:
        m=init(data,prior,g,s)
        x={k:v[:48] for k,v in data[0].items()}
        with torch.no_grad():
            y,r,_=m.predict_packet(x)
            initial=float((y-r-b["fixed"][:48]).abs().max())
            assert initial<1e-6
        mini={k:v[ix[0]] for k,v in dict(b,ref=refs[REFERENCE[g]]).items()}
        loss,terms=objective(m,mini,noise[0])
        safety=0.
        if g.startswith("D"):
            gg=torch.autograd.grad(terms["margin"],list(m.head.parameters()),retain_graph=True)
            safety=float(torch.stack([p.norm() for p in gg]).norm())
            assert safety>0
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(m.head.parameters(),1.,error_if_nonfinite=True))
        assert grad>0 and not any(p.grad is not None for p in m.prior.parameters())
        probes[g]=dict(init=fit92.sha(m.head),initial=initial,grad=grad,safety=safety)
    return dict(probes=probes,meta=artifact(PREV,"pilot")["meta"],stats={
               str(u):{k:v[k].tolist() for k in ("mean","std")} for u,v in moments.items()})


def train(rank):
    assert 0<=rank<3 and os.environ["CUDA_VISIBLE_DEVICES"]==str(rank)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.device_count()==1
    (a,_,_),beta=train97.check_data()
    data=dataset(a,beta)
    for s in SEEDS:
        prior,b=prepare(data,s)
        ix,noise=draws(s)
        draw=sample_hash(ix,noise)
        indices,perturb=ix.cuda(),noise.cuda()
        b={k:v.cuda() for k,v in b.items()}
        old=fit92.sha(prior)
        for g,seed in KEYS[rank::3]:
            if seed!=s:continue
            tag=key(g,s)
            model=init(data,prior,g,s).cuda()
            alpha=REFERENCE[g]
            buffers=dict(b,ref=data[2][alpha].cuda())
            rec=dict(source=FIT,name=g,seed=s,alpha=alpha,base_sha=digest(basepath(s)),
                prior_sha=history()[key("G6",s)]["sha"],draw=draw,init=fit92.sha(model.head),
                learned=sum(p.numel() for p in model.head.parameters()),logs=[],
                mean=model.norm_mean.tolist(),std=model.norm_std.tolist(),gpu=rank)
            opt=torch.optim.AdamW(model.head.parameters(),lr=.003,weight_decay=.001)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0001)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            for j in range(STEPS):
                opt.zero_grad(set_to_none=True)
                batch={k:v[indices[j]] for k,v in buffers.items()}
                loss,terms=objective(model,batch,perturb[j])
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                schedule.step()
                if j+1 in (1,600,STEPS):
                    assert float(grad)>0
                    rec["logs"].append(dict(step=j+1,grad=float(grad),loss=loss.item(),
                                           **{k:float(v.detach()) for k,v in terms.items()}))
                    print(tag,j+1,loss.item(),flush=True)
            torch.cuda.synchronize()
            rec.update(seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1e6,
                       after=fit92.sha(model.head),fixed=fit92.sha(prior))
            assert old==rec["fixed"] and rec["init"]!=rec["after"]
            assert all(p.grad is None and not p.requires_grad for p in prior.parameters())
            path=WEIGHTS/(tag+".pt")
            with path.open("xb") as f:
                torch.save(dict(name=g,seed=s,alpha=alpha,prior_sha=rec["prior_sha"],base_sha=rec["base_sha"],
                        head=model.head.state_dict(),stats=dict(mean=model.norm_mean,std=model.norm_std)),f)
            rec["sha"]=digest(path)
            with (OUT/(tag+".json")).open("x") as f:json.dump(rec,f,allow_nan=False)
            del model,opt,schedule


def fitted():
    records=history()
    for g,s in KEYS:
        k=key(g,s)
        r=load(OUT/(k+".json"))
        assert r["name"]==g and r["seed"]==s and digest(WEIGHTS/(k+".pt"))==r["sha"]
        assert r["alpha"]==REFERENCE[g] and r["prior_sha"]==records[key("G6",s)]["sha"]
        assert r["base_sha"]==records[key("C101",s)]["sha"]
        assert [j["step"] for j in r["logs"]]==[1,600,STEPS]
        records[k]=r
    for s in SEEDS:
        for item in ("draw","init","learned","fixed"):
            assert len({records[key(g,s)][item] for g in NEW})==1
    return records


@torch.inference_mode()
def offline(records):
    from sweep106 import evaluate
    (_,b,_),_=train97.check_data()
    obs={k:b[k] for k in ds.INPUT}
    x=flattened(b)
    rows={}
    for s in SEEDS:
        for g in DG:
            k=key(g,s)
            w=records[k]
            m=load_actor(dict(policy=g,training=s,key=k,dir=w["source"],weights=w["sha"]))
            y,ref,mu=m.predict_packet(x)
            assert torch.isfinite(y).all()
            torch.testing.assert_close(ref+mu.reshape_as(y)*m.norm_std+m.norm_mean,y,atol=1.e-6,rtol=0.)
            def metric(cmd):
                er=(cmd-b["y"].flatten(0,1)).reshape(10,114,5,2,7)
                pos=er[...,:3].norm(dim=-1)*1000.
                return dict(mm=pos.mean().item(),last=pos[:,:,4].mean().item(),jaw=er[...,6].abs().mean().item(),
                            by_root=pos.mean((1,2,3)).tolist())
            values=metric(y)
            if g in NEW:
                assert fit92.sha(m.head)==w["after"]
                off=ref+old_residual(m.prior,x)
            else:off=y
            oldname={.25:"G6",.125:"G6Half",0.:"G6Zero"}[REFERENCE[g]] if g in NEW else g
            rec=dict(pred=values,off=metric(off))
            assert abs(rec["off"]["mm"]-artifact(G6,"verify")[key_for_metric(oldname,s)]["pred"]["mm"])<.0001
            probe=evaluate(m,obs)
            rec.update(sweep=probe["groups"],counts=probe["counts"])
            rows[key_for_metric(g,s)]=rec
    return rows


def key_for_metric(g,s):
    return g+"_"+str(s)


def execute(stage,plan):
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_policy112","test_policy107",
                  "test_robotdata91","test_sweep106","test_stats114"]],False)
        return dict(tests=True)
    if stage=="pilot":
        (a,_,_),beta=train97.check_data()
        return pilot(dataset(a,beta))
    if stage=="fit":
        OUT.mkdir()
        WEIGHTS.mkdir()
        bounded([[sys.executable,"-B","-u","src/fit112.py",str(i)] for i in range(3)])
        return fitted()
    results=offline(fitted())
    f=OUT/"offline.json"
    if stage=="verify":assert load(f)==results
    else:
        assert stage=="evaluate"
        with f.open("x") as stream:json.dump(results,stream,allow_nan=False)
    return results


if __name__=="__main__":train(int(sys.argv[1]))
