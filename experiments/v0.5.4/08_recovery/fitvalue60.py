"""CPU training on complete observed three-way development branches only.

From project root: python -B src/fitvalue60.py development.jsonl NEW_DIRECTORY
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import value60 as V

SEED = 60017
EPOCHS = 150
LR = .015
L2 = .004
COST_WEIGHT = .15


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    """No within-layout leakage. Every record must have an actual outcome for every action."""
    ids, layout_split = set(), {}
    pools = {"train":[], "val":[]}
    with path.open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            row = json.loads(line)
            where = f"line {n}"
            V.require(isinstance(row,dict) and row.get("split") in pools, where+": development records only")
            V.require(all(k in row for k in ("id","seed","x","actor","success","cost")), where+": incomplete")
            key,seed,part = row["id"],row["seed"],row["split"]
            V.require(type(key) is str and key.strip() and key not in ids, where+": missing or repeated id")
            ids.add(key)
            V.require(type(seed) is int and layout_split.setdefault(seed,part)==part, where+": invalid or overlapping layout")
            x = V.array(row["x"], (V.OBS,), where+" x")
            actor = V.array(row["actor"], (V.ACTOR,), where+" actor")
            ok = np.asarray(row["success"])
            V.require(ok.shape==(3,) and ok.dtype.kind in "biuf" and np.isin(ok,[0,1]).all(),where+": success")
            cost = V.array(row["cost"], (3,), where+" cost")
            V.require(np.all((cost>=0)&(cost<=V.MAX_STEPS)), where+": cost outside [0,180]")
            pools[part].append((seed,key,x,actor,ok.astype(float),cost))
    V.require(all(pools.values()), "Nonempty train and val required")
    def pack(rows):
        rows.sort(key=lambda r:(r[0],r[1]))
        return dict(zip(("seed","id","x","actor","success","cost"),map(np.stack,zip(*rows))))
    return pack(pools["train"]),pack(pools["val"])


def projection(h):
    # Left-arm sentinel rows stay at zero, including after centering.
    h = h[np.any(h!=0,axis=1)]
    center = h.mean(axis=0) if len(h) else np.zeros(V.ACTOR)
    axes = np.zeros((V.ACTOR,V.RANK))
    if len(h)>1:
        _,s,vt = np.linalg.svd(h-center,full_matrices=False)
        rank = min(V.RANK,int((s>max(1e-9,s[0]*1.e-8)).sum()))
        if rank:
            basis = vt[:rank].T
            sign = np.sign(basis[np.abs(basis).argmax(0),np.arange(rank)])
            axes[:,:rank] = basis*sign*np.sqrt(len(h))/np.maximum(s[:rank],.10*s[0])
    return center,axes


def objective(par,z,y,t):
    """BCE and auxiliary step loss. Shrink single-class actions to a Jeffreys prior."""
    p,est,h = V.forward(par,z)
    d = est-t
    active = par["cost_sd"]>0
    loss = -np.mean(y*np.log(np.maximum(p,1e-12))+(1.-y)*np.log(np.maximum(1.-p,1e-12)))
    loss += .5*COST_WEIGHT*np.mean(d**2*active)
    dy = np.stack(((p-y)*par["success_mask"],COST_WEIGHT*d*active),axis=2)/y.size
    dh = np.einsum("nao,awo->naw",dy,par["out"])*(1.-h*h)
    grad = dict(w=z.T @ dh.sum(1), embedding=dh.sum(0), out=np.einsum("naw,nao->awo",h,dy))
    for k in grad:
        loss += .5*L2*np.sum(par[k]**2)
        grad[k] += L2*par[k]
    return float(loss),grad


def fit(data,group):
    x,h,y,c = (data[k] for k in ("x","actor","success","cost"))
    V.require(len(x)>0 and group in V.GROUPS, "Empty training set or unknown group")
    if group=="constant":
        return dict(prior=y.mean(0),cost_mean=c.mean(0)),[]
    # Same optimizer, initialization, steps, rank, width and train-only normalization.
    rng = np.random.default_rng(SEED)
    center,axes = projection(h) if group=="intact" else (np.zeros(V.ACTOR),np.zeros((V.ACTOR,V.RANK)))
    par = dict(mean=x.mean(0),scale=np.maximum(x.std(0),1e-5), center=center, axes=axes,
               w=rng.normal(0.,.09,V.SHAPES["w"]),embedding=rng.normal(0.,.05,V.SHAPES["embedding"]),
               out=rng.normal(0.,.07,V.SHAPES["out"]),prior=(y.sum(0)+.5)/(len(y)+1.),
               success_mask=(np.ptp(y,axis=0)>0).astype(float),cost_mean=c.mean(0),
               cost_sd=np.where(np.ptp(c,axis=0)>1.e-8,np.maximum(c.std(0),1.),0.))
    z = V.inputs(group,par,x,h)
    t = (c-par["cost_mean"])/np.maximum(par["cost_sd"],1.)
    m,v,trace = {},{},[]
    for epoch in range(1,EPOCHS+1):
        loss,grad = objective(par,z,y,t)
        V.require(np.isfinite(loss),"Nonfinite training loss")
        if epoch in (1,25,75,EPOCHS):trace.append(dict(epoch=epoch,loss=loss))
        for k,g in grad.items():
            m[k] = .9*m.get(k,0)+.1*g
            v[k] = .999*v.get(k,0)+.001*g*g
            step = LR*(m[k]/(1.-.9**epoch))/(np.sqrt(v[k]/(1.-.999**epoch))+1.e-8)
            par[k] -= step
    return par,trace


def evaluate(data,choice):
    """Score only against measured branch outcomes. Hindsight never enters the policy."""
    i = np.arange(len(choice)),choice
    y,c = data["success"],data["cost"]
    u = V.utility(y,c)
    return dict(n=len(choice),successes=int(y[i].sum()),rate=float(y[i].mean()),
                mean_steps=float(c[i].mean()),mean_utility=float(u[i].mean()),
                mean_regret=float(np.mean(u.max(1)-u[i])),nonconstant=bool(np.unique(choice).size>1),
                counts={a:int((choice==k).sum()) for k,a in enumerate(V.ACTIONS)})


def metrics(model,data):
    x,h = data["x"],data["actor"]
    p,c,u = model.batch(x,h)
    y,t = data["success"],data["cost"]
    choice = u.argmax(1)
    by_action = {a:dict(successes=int(y[:,i].sum()),mean_prob=float(p[:,i].mean()),
                        brier=float(np.mean((p[:,i]-y[:,i])**2)),mean_step_cost=float(t[:,i].mean()),
                        predicted_cost=float(c[:,i].mean()),cost_mae=float(abs(c[:,i]-t[:,i]).mean()))
                 for i,a in enumerate(V.ACTIONS)}
    result = dict(selected=evaluate(data,choice),by_action=by_action,
                  brier=float(np.mean((p-y)**2)),cost_mae=float(abs(c-t).mean()))
    if model.group=="intact":
        p0,c0,u0 = model.batch(x,np.zeros_like(h))
        a0 = u0.argmax(1)
        result["zero_actor"] = dict(selected=evaluate(data,a0),changed=int((choice!=a0).sum()),
                                    mean_abs_prob_change=float(abs(p-p0).mean()),
                                    mean_abs_cost_change=float(abs(c-c0).mean()))
    return result,choice


def run(path,out):
    path,out = Path(path),Path(out)
    train,val = load(path)
    out.mkdir(exist_ok=False,parents=True)
    cfg = dict(version=V.VERSION,actions=V.ACTIONS,seed=SEED,epochs=EPOCHS,lr=LR,l2=L2,
               cost_weight=COST_WEIGHT,penalty=V.PENALTY,max_steps=V.MAX_STEPS,width=V.WIDTH,
               actor_dim=V.ACTOR,rank=V.RANK,features=V.OBS,data_sha256=sha(path),
               code={k:sha(Path(__file__).with_name(k)) for k in ("value60.py","fitvalue60.py")},
               protocol="Fixed CPU Adam, full-batch independent BCE plus standardized step error. "
               "One-class actions use (hits+0.5)/(n+1). Constant uses actual training means. "
               "Actor PCA uses nonzero training activations only. No validation selection. "
               "Utility p-0.10*steps/180, first maximum wins. Outcomes are paired within state.")
    info = {s:dict(n=len(d["x"]),seeds=np.unique(d["seed"]).tolist(),
                   actor_present=int(np.any(d["actor"]!=0,axis=1).sum()),
                   successes=d["success"].sum(0).astype(int).tolist(),mean_cost=d["cost"].mean(0).tolist())
            for s,d in (("train",train),("val",val))}
    report = dict(config=cfg,data=info,metrics={},fixed={a:evaluate(val,np.full(len(val["x"]),i))
                  for i,a in enumerate(V.ACTIONS)},hindsight=evaluate(val,V.utility(val["success"],val["cost"]).argmax(1)))
    decisions={}
    for group in V.GROUPS:
        par,trace = fit(train,group)
        dest = out/(group+".npz")
        np.savez_compressed(dest,version=V.VERSION,actions=V.ACTIONS,group=group,penalty=V.PENALTY,
                            max_steps=V.MAX_STEPS,**par)
        model = V.Value60(dest)
        measure,choice = metrics(model,val)
        measure.update(train=metrics(model,train)[0]["selected"],trace=trace,sha256=sha(dest))
        if group=="intact":measure["rank"]=int(np.count_nonzero(np.any(par["axes"]!=0,axis=0)))
        report["metrics"][group] = measure
        decisions[group]=choice
        for x,h,k in zip(val["x"],val["actor"],choice):
            pred = model.predict(x.tolist(),h.tolist())
            V.require(pred["action"]==k,"Single-state decision differs from batch")
        print(group,measure["selected"])
    a,b = decisions["intact"],decisions["obs"]
    y = val["success"]
    diff = y[np.arange(len(a)),a]-y[np.arange(len(a)),b]
    report["intact_vs_obs"]=dict(changed=int((a!=b).sum()),wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    with (out/"summary.json").open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.jsonl,args.out)
