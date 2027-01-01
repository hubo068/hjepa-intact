"""VII. All interventions and controls are fitted before any Isaac scores are read."""
import hashlib,json,os,sys,time
import torch
import fit112 as prev
import train97,fit92,dyn116,spatial116 as sp,policy116 as pol
from policy116 import ds,key,load_actor
from protocol116 import (FIT,ROOT,OLD,PREV,PG,SEEDS,REFERENCE,config,contract,artifact,
                         digest,load,bounded,run_many)
OUT=ROOT/"runs"/FIT
WEIGHTS=ROOT/"weights"/FIT
DYN=dyn116.GROUPS
NEW=(*sp.NEW,"Clock",*DYN)
KEYS=[(g,s) for s in SEEDS for g in NEW]
STEPS=prev.STEPS
UPDATES=2*(7*STEPS+5*fit92.STEPS)


def slots(rank):
    # Clock is fitted on the same rank *after* its frozen Zero checkpoint.
    for i,(name,s) in enumerate(KEYS):
        target=(KEYS.index(("Zero",s)) if name=="Clock" else i)%3
        if target==rank:yield name,s


def design():
    files=ds.inputs91()+["src/"+f+".py" for f in ("test_spatial116","test_dyn116","test_clock116",
          "test_robotdata91","test_stats118","test_stats104","test_stats114","test_policy112")]
    return contract(FIT,files,dict(unit={},pilot={},fit=dict(gpu_seconds=config()["allocation"][FIT],
         updates=UPDATES),evaluate={},verify={}),"Separate spatial feedback, jitter, G6 proposal, progress and dynamics",
         criterion="24 final fits. Matched draws and initialization within each family. No blind roots. All outputs finite, trained paths active, reload and verify on CPU twice. Never select by score.",
         hypothesis="Live feedback, two-packet correction and visual dynamics may offset drift. Zero and progress substitution can fail.",
         training=[key(*k) for k in KEYS],seeds=list(SEEDS),groups=list(PG),
         steps=STEPS,batch=prev.BATCH,dyn_steps=fit92.STEPS,dyn_batch=fit92.BATCH,
         grid=REFERENCE,sample="34 ordinary successful training trajectories. 114 packets each. Ten separate development trajectories.",
         loss="R12 minus feedback, jitter or frozen residual. Robust adds demonstrated closing/hold emphasis and .5 next-packet propagation. Clock predicts within-task tokens and skills using only causal observations. BC and INTACT use matched predicted-goal action supervision. I00 adds goal teacher and SIGReg. I10/I01 cross forward .1 and visual inverse .1.",
         optimizer="Frozen branch and phase: AdamW .003 cosine to .0001, 1200 updates of 256. From scratch: AdamW .0005, 600 updates of 16 sequences each supervising seven transitions. WD .001, clip 1.")


def history():
    old=artifact(OLD,"fit")
    return {key(g,s):old[key(g,s)] for s in SEEDS for g in pol.OLD}


def dataset(a,beta):
    x,y,refs,moments=prev.dataset(a,beta)
    ref=refs[.0625]=sp.reference(x,.0625,beta)
    torch.testing.assert_close(ref,(refs[.125]+refs[0.])*.5,atol=1.e-6,rtol=0.)
    stats=moments[.0625]=ds._moments(y,ref)
    torch.testing.assert_close(ds.decode91(ds.normalize91(y-ref,stats),stats)+ref,y,atol=2.e-6,rtol=0.)
    return x,y,refs,moments


def init(g,s,prior,data):
    torch.manual_seed(s+112)
    if g=="Clock":return pol.Phase()
    return sp.Relative(g,prior,data[3][REFERENCE[g]]).train()


def phase_input(x):
    return {k:x[k] for k in ("ids","skills","robot","prev","goals")}


def pilot(a,beta):
    data=dataset(a,beta)
    s=SEEDS[0]
    prior,b=prev.prepare(data,s)
    x,_,refs,moments=data
    probes={}
    ix,noise=prev.draws(s)
    for g in sp.NEW:
        m=init(g,s,prior,data)
        with torch.no_grad():
            y,r,_=m.predict_packet({k:v[:48] for k,v in x.items()})
            expected=0. if g=="Direct" else b["fixed"][:48]
            initial=float((y-r-expected).abs().max())
            assert initial<1e-6
        batch={k:v[ix[0]] for k,v in sp.buffers(b,refs[REFERENCE[g]]).items()}
        loss,terms=sp.objective(m,batch,noise[0])
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(m.head.parameters(),1.,error_if_nonfinite=True))
        assert grad>0 and not any(p.grad is not None for p in m.prior.parameters())
        probes[g]=dict(init=fit92.sha(m.head),initial=initial,grad=grad,
                       terms={k:float(v.detach()) for k,v in terms.items()})
    clock=init("Clock",s,prior,data)
    batch={k:v[ix[0]] for k,v in phase_input(x).items()}
    loss,_=clock.objective(batch)
    loss.backward()
    probes["Clock"]=dict(init=fit92.sha(clock),grad=float(torch.nn.utils.clip_grad_norm_(
        clock.parameters(),1.,error_if_nonfinite=True)))
    assert probes["Clock"]["grad"]>0
    seq=dyn116.sequence(a,fit92.draw(s)[0])
    for g in DYN:
        m=dyn116.create(g,s,beta,moments[.125])
        probes[g]=dict(init=fit92.sha(m),**dyn116.pilot(m,seq))
    return dict(probes=probes,meta=artifact(PREV,"pilot")["meta"],stats={
               str(u):{k:v[k].tolist() for k in ("mean","std")} for u,v in moments.items()})


def optimize(model,unit,g,s,rank,draw,objective):
    dyn=g in DYN
    steps=fit92.STEPS if dyn else STEPS
    rec=dict(source=FIT,name=g,seed=s,alpha=REFERENCE[g],gpu=rank,draw=draw,init=fit92.sha(unit),
             learned=sum(p.numel() for p in unit.parameters() if p.requires_grad),logs=[])
    opt=torch.optim.AdamW(unit.parameters(),lr=.0005 if dyn else .003,weight_decay=.001)
    scheduler=None if dyn else torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for i in range(steps):
        if dyn:torch.manual_seed(s*10000+i+1)
        opt.zero_grad(set_to_none=True)
        loss,terms=objective(i)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(unit.parameters(),1.,error_if_nonfinite=True)
        if i+1 in (1,steps//2,steps):
            assert float(grad)>0
            rec["logs"].append(dict(step=i+1,grad=float(grad),loss=loss.item(),
                gradients=train97.gradients(model) if dyn else {},
                terms={k:float(v.detach()) for k,v in terms.items()}))
        opt.step()
        if scheduler:scheduler.step()
    torch.cuda.synchronize()
    rec.update(seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1e6,
               after=fit92.sha(unit))
    assert rec["init"]!=rec["after"]
    return rec


def train(rank):
    assert 0<=rank<3 and os.environ["CUDA_VISIBLE_DEVICES"]==str(rank)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.device_count()==1
    (a,_,_),beta=train97.check_data()
    data=dataset(a,beta)
    tensor={k:v.cuda() for k,v in a.items() if k in (*ds.INPUT,"y")}
    for s in SEEDS:
        prior,b=prev.prepare(data,s)
        ix,noise=prev.draws(s)
        draw=prev.sample_hash(ix,noise)
        indices,perturb=ix.cuda(),noise.cuda()
        old=fit92.sha(prior)
        for g,seed in slots(rank):
            if seed!=s:continue
            tag=key(g,s)
            ck=dict(name=g,seed=s,alpha=REFERENCE[g])
            if g in DYN:
                stats=data[3][.125]
                m=dyn116.create(g,s,beta,stats).cuda()
                actor=fit92.sha(m.core.intent_actor)
                rows=fit92.draw(s)
                rec=optimize(m,m,g,s,rank,hashlib.sha256(rows.tobytes()).hexdigest(),
                         lambda i:m.objective(dyn116.sequence(tensor,rows[i])))
                rec.update(actor=actor,actor_after=fit92.sha(m.core.intent_actor))
                assert actor!=rec["actor_after"]
                ck.update(beta=beta,stats=stats,model=m.state_dict())
            else:
                m=init(g,s,prior,data).cuda()
                buffers=phase_input(data[0]) if g=="Clock" else sp.buffers(b,data[2][REFERENCE[g]])
                buffers={k:v.cuda() for k,v in buffers.items()}
                def objective(i):
                    batch={k:v[indices[i]] for k,v in buffers.items()}
                    return m.objective(batch) if g=="Clock" else sp.objective(m,batch,perturb[i])
                rec=optimize(m,m if g=="Clock" else m.head,g,s,rank,draw,objective)
                if g=="Clock":
                    rec["zero_sha"]=digest(WEIGHTS/(key("Zero",s)+".pt"))
                    ck.update(clock=m.state_dict(),zero_sha=rec["zero_sha"])
                else:
                    rec.update(fixed=fit92.sha(prior),base_sha=digest(pol.basepath(s)),
                               prior_sha=history()[key("G6",s)]["sha"])
                    assert old==rec["fixed"] and all(p.grad is None and not p.requires_grad for p in prior.parameters())
                    ck.update(head=m.head.state_dict(),stats=dict(mean=m.norm_mean,std=m.norm_std),
                              prior_sha=rec["prior_sha"],base_sha=rec["base_sha"])
                del buffers
            path=WEIGHTS/(tag+".pt")
            with path.open("xb") as f:torch.save(ck,f)
            rec["sha"]=digest(path)
            with (OUT/(tag+".json")).open("x") as f:json.dump(rec,f,allow_nan=False)
            print("trained",tag,round(rec["seconds"],2),flush=True)
            del m,ck


def fitted():
    records=history()
    for g,s in KEYS:
        k=key(g,s)
        r=load(OUT/(k+".json"))
        assert r["name"]==g and r["seed"]==s and digest(WEIGHTS/(k+".pt"))==r["sha"]
        assert r["alpha"]==REFERENCE[g] and (g,s) in slots(r["gpu"])
        steps=fit92.STEPS if g in DYN else STEPS
        assert [j["step"] for j in r["logs"]]==[1,steps//2,steps]
        records[k]=r
    for s in SEEDS:
        for item in ("draw","init","learned","fixed"):
            assert len({records[key(g,s)][item] for g in (*sp.NEW,"R12")})==1
        for item in ("draw","init","actor"):
            assert len({records[key(g,s)][item] for g in DYN})==1
        assert records[key("I11",s)]["draw"]==records[key("C101",s)]["draw"]
        assert records[key("Clock",s)]["zero_sha"]==records[key("Zero",s)]["sha"]
    return records


@torch.inference_mode()
def offline(records):
    (_,b,_),_=train97.check_data()
    x=prev.flattened(b)
    rows={}
    for s in SEEDS:
        for g in PG:
            k=key(g,s)
            w=records[k]
            m=load_actor(dict(policy=g,training=s,key=k,dir=w["source"],weights=w["sha"]))
            if g in NEW:
                unit=m if g in DYN else m.clock if g=="Clock" else m.head
                assert fit92.sha(unit)==w["after"]
            y,ref,mu=m.predict_packet(x)
            assert torch.isfinite(y).all()
            torch.testing.assert_close(ref+mu.reshape_as(y)*m.norm_std+m.norm_mean,y,atol=1.e-6,rtol=0.)
            err=(y-b["y"].flatten(0,1)).reshape(10,114,5,2,7)
            pos=err[...,:3].norm(dim=-1)*1000.
            jaw=b["y"].reshape(10,114,5,2,7)[...,6]
            last=x["prev"][:,-1].reshape(10,114,2,7)[...,6]
            pre=torch.cat((last[:,:,None],jaw[:,:,:-1]),2)
            closing=jaw-pre>.03
            sustain=torch.minimum(jaw,pre)>.7
            rec=dict(mm=pos.mean().item(),last=pos[:,:,4].mean().item(),jaw=err[...,6].abs().mean().item(),
                    by_root=pos.mean((1,2,3)).tolist(),n_close=int(closing.sum()),n_hold=int(sustain.sum()),
                    close_z_mm=err[...,2][closing].abs().mean().item()*1000.,
                    hold_mm=pos[sustain].mean().item())
            if g in pol.OLD:
                assert abs(rec["mm"]-artifact(OLD,"verify")[k]["pred"]["mm"])<1.e-4
            if g=="Clock":
                active=x["ids"]>0
                rec.update(active=int(active.sum()),
                    phase_hit=int((m.estimate["ids"][active]==x["ids"][active]).sum()),
                    skill_hit=int((m.estimate["skills"][active]==x["skills"][active]).sum()))
            rows[k]=rec
    return rows


def execute(stage,plan):
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_spatial116","test_dyn116",
                   "test_clock116","test_stats118","test_robotdata91","test_policy112"]],False)
        return dict(tests=True)
    if stage=="pilot":
        (a,_,_),beta=train97.check_data()
        return pilot(a,beta)
    if stage=="fit":
        OUT.mkdir()
        WEIGHTS.mkdir()
        bounded([[sys.executable,"-B","-u","src/fit116.py",str(i)] for i in range(3)])
        return fitted()
    results=offline(fitted())
    f=OUT/"offline.json"
    if stage=="verify":assert load(f)==results
    else:
        assert stage=="evaluate"
        with f.open("x") as stream:json.dump(results,stream,allow_nan=False)
    return results


if __name__=="__main__":train(int(sys.argv[1]))
