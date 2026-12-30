"""Closed-loss alarms, calibrated on held-out training roots only.

No action intercept. Runtime features are the observed arm, prior issued
commands, colour dispatch, estimated goals and frozen view embeddings.
Whether there is a physically proven grip is itself predicted. Ground truth
is used only to form training targets and by the independent scorer.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from metrics74 import score, threshold, validate, platt, FP_PER_EPISODE, HORIZONS, require
from switch74 import train_switch, score_switch, colors

RISK_STEPS, RISK_SEED, FOLDS = 250, 7410, 7
FIELDS = ("robot","prev","ids","goals","views")
KEEP = (*FIELDS,"seed","skills","object_risk","object_lost")
ARCHIVE = "3163b0097e3597ce9ab654a51ee114321831294de976988ea56281e0ad71c4aa"


def features(robot, prev, ids, goals, views):
    """Each arm gets its own wrist. No future command or policy clocks."""
    n=len(ids)
    state=robot.float()[..., :14].reshape(n,5,2,7).transpose(1,2)
    command=prev.float().reshape(n,5,2,7).transpose(1,2)
    scale=state.new_tensor([.15,.26,.16,1.,1.,1.,1.])
    measured=state*scale
    pos=measured[..., :3]
    xy=pos[..., -1, :2]
    g=goals.float()
    # Signed motion and tracking residuals, compressed with asinh to avoid
    # a few large opening transients dominating the scale of closed grasps.
    err=((command-state)*scale)/state.new_tensor([.005,.005,.005,.02,.02,.02,.001])
    lag=err.asinh()
    motion=(measured[..., -1,:]-measured[..., 0,:])
    rel=xy.repeat(1,1,2)-g
    distances=rel.view(n,2,2,2).norm(dim=-1)
    grip=(measured[...,6]-1.).mul(100).asinh()
    cmd_grip=(command[...,6]-1.).mul(100).asinh()
    jaw_delta=(measured[...,1:,6]-measured[...,:-1,6]).mul(1000).asinh()
    speed=(pos[...,1:,:]-pos[...,:-1,:]).norm(dim=-1)
    aggregate=torch.cat((lag.mean(-2),lag.std(-2),lag[..., -1,:],
                         measured[..., -1,:],motion,grip,cmd_grip,jaw_delta,speed,
                         g,rel,distances,F.one_hot(colors(ids),4).float()),-1)
    # Fixed feature pooling in non-overlapping channels, avoiding full DINO
    # fine-tuning on the very small number of physical events.
    v=views.float().view(n,3,24,16).mean(-1)
    return torch.cat((aggregate,v[:,1:],v[:,:1].expand(-1,2,-1)),-1)


def feature_batch(d):
    arrays=[torch.as_tensor(d[k]).flatten(0,1) for k in FIELDS]
    result=torch.cat([features(*(v[i:i+512] for v in arrays)) for i in range(0,len(arrays[0]),512)])
    require(bool(torch.isfinite(result).all()), "nonfinite sensor input")
    return result.view(*d["ids"].shape,-1)


class Predictor(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer("mu",torch.zeros(width))
        self.register_buffer("sd",torch.ones(width))
        self.net=nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Dropout(.25),
                               nn.Linear(96,48),nn.SiLU(),nn.Linear(48,3))

    def forward(self,x):
        return self.net(((x-self.mu)/self.sd).clamp(-5,5))


def train_fold(x, active, held, lost, seed):
    torch.manual_seed(seed)
    x=x[active]
    y=lost[active].float()
    grip=held[active]
    model=Predictor(x.shape[-1])
    model.mu.copy_(x.mean(0))
    model.sd.copy_(x.std(0).clamp_min(.001))
    indices=[torch.where(m)[0] for m in (grip, y[:,1]>0)]
    require(all(len(i)>0 for i in indices),"fold support")
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,RISK_STEPS,eta_min=.00015)
    for step in range(RISK_STEPS):
        # The hold head sees the unaltered prevalence. Conditional-loss
        # training over-samples positive windows. OOF calibration restores
        # the observed base rate without seeing any development outcome.
        j=torch.cat([torch.randint(len(x),(128,))]+[v[torch.randint(len(v),(n,))]
                     for n,v in zip((96,32),indices)])
        out=model(x[j])
        rank=F.binary_cross_entropy_with_logits(out[128:,:2],y[j[128:]])
        gate=F.binary_cross_entropy_with_logits(out[:128,-1],grip[j[:128]].float())
        loss=rank+gate
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if step==0:
            grad0=float(norm)
        opt.step()
        sched.step()
    return model.eval(),dict(seed=seed,active=len(x),held=int(grip.sum()),
                             positive=y.sum(0).tolist(),grad_first=grad0,grad_last=float(norm),
                             loss_last=float(loss.detach()))


def calibrate(logit, target, at_risk, active):
    params=[]
    for j in range(3):
        mask=at_risk if j<2 else active
        y=target[...,j] if j<2 else at_risk
        params.append(platt(logit[...,j][mask].numpy(), y[mask].numpy()))
    return torch.tensor(np.stack(params),dtype=torch.double)


def calibrated(logit, params):
    p=(logit.double()*params[:,0]+params[:,1]).sigmoid()
    cond=torch.stack([torch.minimum(p[...,0],p[...,1]),p[...,1]],-1)
    held=p[...,2]
    return cond,held,cond*held[...,None]


class Risk74:
    def __init__(self,path,device="cpu"):
        t=torch.load(path, map_location="cpu",weights_only=True)
        self.cal=t["cal"].to(device)
        self.threshold=t["threshold"].to(device)
        self.models=[]
        for weights in t["folds"]:
            model=Predictor(t["width"])
            model.load_state_dict(weights)
            self.models.append(model.eval().to(device))
        require(len(self.models)==FOLDS and self.cal.shape==(3,2),"invalid calibration")

    @torch.inference_mode()
    def estimate(self,x,ids):
        logit=torch.stack([m(x) for m in self.models]).mean(0)
        p,held,joint=calibrated(logit,self.cal)
        return p,held,(joint>self.threshold)&(ids[...,None]>0)

    @torch.inference_mode()
    def predict(self,robot,prev,ids,goals,views):
        """Conditional probabilities and observable alerts, both [batch,arm,horizon]."""
        p,_,alert=self.estimate(features(robot,prev,ids,goals,views),ids)
        return p,alert


def train_risk(d,keys,out):
    validate(d)
    x=feature_batch(d)
    active=torch.as_tensor(d["ids"])>0
    target=torch.as_tensor(d["object_lost"]).bool()
    risk=torch.as_tensor(d["object_risk"]).bool()
    # Horizon masks coincide for the frozen data. Do not silently use the
    # 5-step labels on a right-censored 20-step hold.
    require(torch.equal(risk[...,0],risk[...,1]),"different horizon supports")
    held=risk[...,1]
    seen=np.zeros(len(d["seed"]),int)
    logits=torch.zeros((*active.shape,3))
    models=[]
    history=[]
    for fold,test in enumerate(keys):
        mask=np.isin(d["seed"],test)
        seen+=mask
        require(mask.any() and (~mask).any(),"invalid fold")
        model,meta=train_fold(x[~mask],active[~mask],held[~mask],target[~mask],RISK_SEED+fold)
        models.append(model.state_dict())
        with torch.no_grad():
            logits[mask]=model(x[mask])
        history.append(dict(meta,withheld=test))
    require((seen==1).all(),"not exactly one excluded model per training trajectory")
    pars=calibrate(logits,target,held,active)
    p,hold,joint=calibrated(logits,pars)
    cuts=[]
    for j,h in enumerate(HORIZONS):
        valid=active & torch.tensor((np.arange(20,590,5)+h)<=590)[None,:,None]
        cuts.append(threshold(joint[...,j][valid].numpy(),target[...,j][valid].numpy(),
                              int(FP_PER_EPISODE*len(d["seed"]))))
    cut=torch.tensor(cuts,dtype=torch.double)
    alarms=((joint>cut)&active[...,None]).numpy()
    stats=score(d,p.numpy(),hold.numpy(),alarms)
    require(all(stats[str(h)]["active"]["fp_per_episode"]<=FP_PER_EPISODE for h in HORIZONS),
            "alarm budget calibration")
    with (out/"hazard74.pt").open("xb") as stream:
        torch.save(dict(cal=pars,threshold=cut,folds=models,width=x.shape[-1]),stream)
    with (out/"oof74.npz").open("xb") as f:
        np.savez_compressed(f,logits=logits.numpy(),alarm=alarms,seed=d["seed"],ids=d["ids"],
                            lost=d["object_lost"],held=d["object_risk"])
    return dict(training=history,steps=RISK_STEPS,platt=pars.tolist(),threshold=cuts,
                calibration=stats,scope="OOF models only, calibration is fitted on these scores")


def minimal(d):
    return {k:d[k] for k in KEEP}


def concat(groups):
    return {k:np.concatenate([g[k] for g in groups]) for k in KEEP}


def historical():
    """Old 40-layout Split evaluation. No selection, tuning or training here."""
    from baseline62 import digest
    from design65 import read
    from predict69 import logged
    cfg=Path("logs/v055g_screen.json")
    require(digest(cfg)==ARCHIVE,"wrong historical manifest")
    jobs=[j for j in read(cfg)["jobs"] if j["policy"]=="Split"]
    jobs.sort(key=lambda j:(j["training"],j["panel"]))
    require(len(jobs)==16 and len({j["run"] for j in jobs})==16,"missing historical jobs")
    source=Path("runs/v055g_report")
    old=read(source/"forecasts.json")
    data,events,training=[],[],[]
    for j in jobs:
        folder=Path("runs")/j["run"]
        for k,sha in read(source/(j["run"]+".json"))["source"].items():
            require(digest(folder/k)==sha,"different recording")
        d,ev=logged(j)
        events.extend(ev)
        training.extend([j["training"]]*len(ev))
        data.append(minimal(dict(d,seed=np.array(j["seeds"]))))
    all_rows=concat(data)
    require(len(all_rows["seed"])==160 and len(set(all_rows["seed"]))==40,"historical denominator")
    for i,s in enumerate(range(681,685)):
        sl=slice(i*40,i*40+40)
        require(set(training[sl])=={s} and old["Split_"+str(s)]["physical"]==events[sl],
                "incorrect event match")
        np.testing.assert_array_equal(all_rows["seed"][sl],all_rows["seed"][:40])
    return all_rows, events, training


def secondary(d,events,training):
    """The original Split seed is an episode attribute, not an independent layout."""
    out={}
    for i in range(681,685):
        select=np.asarray(training)==i
        require(int(select.sum())==40,"expected 40 paired layouts")
        out[str(i)]=(minimal({k:v[select] for k,v in d.items()}),
                     [e for e,m in zip(events,select) if m], select)
    return out


def panels(extra,history):
    import dataset69 as ds
    from design65 import read
    from metrics74 import COLORS
    for changed in (False,True):
        name="intervention" if changed else "ordinary"
        meta=read(ds.CACHE/("label_fix_dev.json" if changed else "label_dev.json"))
        d=minimal(ds.load(["dev"],changed))
        require(meta["seed"]==d["seed"].tolist(),"different development roots")
        yield name,d,meta["events"],None
    if extra:
        import collect73
        d=minimal(collect73.load(["dev"]))
        rows=read(collect73.CACHE/"retry_dev.json")["rows"]
        require([r["seed"] for r in rows]==d["seed"].tolist(),"different retry roots")
        ev=[{k:row["closed_events"] if j==row["c"] else []
             for j,k in enumerate(COLORS)} for row in rows]
        yield "retry",d,ev,None
    if history:
        yield ("historical_split",*historical())


def evaluate(out, extra, history, train_ids, verify):
    from baseline62 import digest
    results={}
    model=Risk74(out/"hazard74.pt")
    for name,d,ev,seeds in panels(extra,history):
        require(not set(d["seed"]) & train_ids, "training layout leakage")
        x=feature_batch(d)
        cond,held,alarms=[p.numpy() for p in model.estimate(x,torch.as_tensor(d["ids"]))]
        raw=out/(name+".npz")
        record=dict(ids=d["ids"],layout=d["seed"],risk=d["object_risk"],lost=d["object_lost"],
                    conditional=cond,held=held,alarm=alarms)
        if seeds is not None:
            record["training"]=np.array(seeds)
        if not verify:
            with raw.open("xb") as stream:
                np.savez_compressed(stream,**record)
        with np.load(raw) as z:
            require(set(z.files)==set(record),"wrong raw fields")
            for k,v in record.items():
                np.testing.assert_array_equal(z[k],v)
            metrics=score(dict(seed=z["layout"],ids=z["ids"],object_risk=z["risk"],
                               object_lost=z["lost"]),z["conditional"],z["held"],z["alarm"],ev)
        metrics.update(sha=digest(raw))
        if seeds is not None:
            metrics["seeds"]={k:score(sub,cond[s],held[s],alarms[s],events)["20"]["risk"]
                              for k,(sub,events,s) in secondary(d,ev,seeds).items()}
            t=metrics["20"]
            require((t["risk"]["positives"],t["risk"]["n"],t["physical"]["events"])==(30,7730,11),
                    "historical regression coverage")
        if not extra:
            metrics["switch"]=score_switch(d,out/"switch74.pt")
        results[name]=metrics
        print(name,"20 step",metrics["20"]["risk"],metrics["20"]["active"]["fp_per_episode"],
              flush=True)
    return results


def train_sources(extra):
    import dataset69 as ds
    from design65 import TAGS,read,LOCK
    tags=TAGS[:7]
    splits=read(LOCK)["seeds"]
    keys=[splits[k] for k in tags]
    ids=set(sum(keys,[]))
    require(len(ids)==70 and not ids.intersection(splits["dev"]),"train/dev overlap")
    training=[minimal(ds.load(tags,k)) for k in (False,True)]
    if extra:
        import collect73
        training.append(minimal(collect73.load(tags)))
    for d in training:
        np.testing.assert_array_equal(d["seed"],sum(keys,[]))
    return concat(training),keys,ids


def run(out,extra,history,verify):
    from baseline62 import save,digest
    from design65 import read
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if not verify:
        out.mkdir(parents=True,exist_ok=False)
    summary=out/"summary74.json"
    d,keys,ids=train_sources(extra)
    if verify:
        s=read(summary)
        require((s["extra"],s["history"])==(extra,history),"different evaluation")
        for f,h in s["files"].items():
            require(digest(out/f)==h,"changed branch artifact")
        with np.load(out/"oof74.npz") as cache:
            for k,key in (("seed","seed"),("ids","ids"),("held","object_risk"),("lost","object_lost")):
                np.testing.assert_array_equal(cache[k],d[key])
            logits=cache["logits"]
        pars=calibrate(torch.as_tensor(logits),torch.as_tensor(d["object_lost"]).bool(),
                       torch.as_tensor(d["object_risk"][...,1]).bool(),torch.as_tensor(d["ids"]>0))
        np.testing.assert_array_equal(pars.numpy(),s["risk"]["platt"])
        results=evaluate(out,extra,history,ids,True)
        require(s["results"]==results,"physical forecast replay changed")
    else:
        s=dict(extra=extra,history=history,train_roots=70,training_episodes=len(d["seed"]))
        if not extra:
            s["switch"]=train_switch(d,out/"switch74.pt")
        s["risk"]=train_risk(d,keys,out)
        s["results"]=evaluate(out,extra,history,ids,False)
        s["files"]={p.name:digest(p) for p in out.iterdir() if p.is_file()}
        save(summary,s)
        require(s==read(summary),"result serialization")
    print("verified" if verify else "trained",digest(summary),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--extra",action="store_true")
    cli.add_argument("--skip-history",action="store_true")
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    run(args.out,args.extra,not args.skip_history,args.verify)
