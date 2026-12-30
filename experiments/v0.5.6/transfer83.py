"""V0.5.6 paired, offline transfer of five-step bimanual motion.

Use the locked train/validation windows, never the sealed evaluation episodes.
No V055 source weights or target-derived action scales. The forward target is
a stop-gradient visual/proprioceptive representation, the separate inverse
reader sees only detached future image features. Neither is called for act().
This is an offline analogue of Split, without simulator object supervision.

python -B src/transfer83.py --out runs/v056_transfer83 [--verify]
"""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import transfer75 as X
import triplet62 as T
import windows62 as W
from triplet62 import require


METHODS = ("BC", "I00", "Latent", "Split")
SEEDS = (8301, 8302)
SHOTS = (6, 48)
MODES = ("Scratch", "Transfer", "ResetActor")
TASKS = ("blocks", "fruit", "buttons")
BATCH, STEPS = 24, 90
LOCKS = {k:v for k,v in X.FIXED.items() if k.startswith(("cache/", "artifacts/"))}
CODE = ("intact", "windows62", "actor62", "triplet62", "metrics62", "transfer75",
        "transfer83", "test_transfer83")
AUX = ("future_state", "future_dino", "long_dino", "long_valid")


def stages():
    """Yield (stage, parent, actor reset) in topological order, once per source."""
    yield "source", None, False
    for n in SHOTS:
        for task in TASKS[1:]:
            for mode in MODES:
                yield f"{n}_{task}_{mode}", None if mode == "Scratch" else "source", mode == "ResetActor"
        # Reuse the fruit-only Transfer checkpoint exactly; never train a duplicate.
        yield f"{n}_Sequential", f"{n}_fruit_Transfer", False
        for regime in ("Replay", "Joint"):
            middle = f"{n}_{regime}_mid"
            yield middle, "source", False
            yield f"{n}_{regime}", middle, False


def design83():
    count = len(METHODS)*len(SEEDS)
    return dict(inputs=sorted(list(LOCKS)+["src/"+x+".py" for x in CODE]),
        jobs=count*len(list(stages())), updates=count*STEPS*(1+len(list(stages()))),
        seeds=list(SEEDS), methods=list(METHODS), tasks=list(TASKS), shots=list(SHOTS),
        modes=list(MODES), roots_per_task=12, cpu_threads=4, batch=BATCH,
        steps=dict(source=2*STEPS, adaptation_stage=STEPS),
        sample="uniform episode then packet, identical schedules across methods and initialization modes",
        scale="V01 training states and R2 moments of 48 block training episodes only",
        optimizer="AdamW lr .00015 decay .01 cosine to .000025, clip 1, fresh optimizer per stage",
        inputs_actor=list(X.OBS), auxiliary_only=list(AUX),
        objective="all stages direct Huber + .03 NLL + .1 sigreg; BC independent MLP, I00 INTACT "
                  "Actor; Latent adds next latent MSE, Split adds .1 each visual inverse +5/+20. "
                  "No simulator object labels. Matched updates and examples, not matched FLOPs.",
        adaptation="Fresh seeds for Scratch and for the deployment head of ResetActor. "
                   "Others inherit block weights. New task tokens start at block token.",
        continual=dict(Sequential=[[0,24,0],[0,0,24]], Replay=[[8,16,0],[4,4,16]],
                       Joint=[[6,10,8],[6,10,8]], order=list(TASKS),
                       exposure="Joint reshuffles exactly Replay's packet multiset across both stages"),
        metric="equal validation episodes, mean across two training seeds per episode, 5x2 XYZ mm (lower better)",
        tests="two-sided exact sign flips and 20k episode percentile bootstrap, one Holm family: "
              "Transfer vs Scratch/ResetActor and Latent-I00/Split-Latent in Transfer, "
              "Replay-Sequential/Joint-Replay per task. Forgetting deltas descriptive.",
        domain="recorded 20 Hz histories and future action labels; no autonomous success, layout or zero-shot claim")


def frozen():
    for path,digest in LOCKS.items():
        require(T.sha(Path(path)) == digest, "input drift "+path)
    split = T.split()
    roots = {}
    for t,name in enumerate(T.TASKS):
        sp = split[name]
        roots[TASKS[t]] = {"val": sorted(sp["val"]), **{str(n):X.tracks(sp,n) for n in SHOTS}}
    plan = design83()
    plan.update(roots=roots, data=LOCKS, code={k:T.sha(Path(k)) for k in plan["inputs"] if k.startswith("src/")})
    return plan


def normalize(d, norm=None):
    """Use raw window fields, ignoring the historical three-task normalizer."""
    for k,v in d.items():
        if v.dtype.kind == "f":
            d[k] = np.asarray(v,dtype=np.float32)
            require(np.isfinite(d[k]).all(),"nonfinite "+k)
    s0 = d["s0"] = d["state_seq"][:,-1].copy()
    if norm is None:
        block = d["task"] == 0
        am,astd = W._moments(W.encode(s0[block], d["raw"][block]))
        state = T.read(W.V01)["state"]
        norm = dict(am=am,astd=astd,sm=np.array(state["mean"][:14],np.float32),
                    ss=np.array(state["std"][:14],np.float32),rep="R2")
    require(all(norm[k].shape==(14,) and np.isfinite(norm[k]).all() for k in W.NORM)
            and (norm["ss"]>0).all() and (norm["astd"]>0).all(),"invalid block scale")
    def relative(x):
        return ((W.encode(s0,x)-norm["am"])/norm["astd"]).astype(np.float32)
    d["action"] = relative(d["raw"])
    for k in ("history","prev_action"):
        d[k] = relative(d[k])
    d["tracking"] = d["prev_action"]-relative(d["state_seq"])
    for k in ("state_seq","future_state"):
        d[k] = (d[k]-norm["sm"])/norm["ss"]
    return d,norm


def sample(d, roots, task, size, steps, batch, seed):
    ids = roots[TASKS[task]][str(size)]
    rng = np.random.default_rng(seed)
    selected = rng.choice(ids,size=(steps,batch))
    ix = np.empty_like(selected)
    for ep in ids:
        candidates = np.flatnonzero((d["task"]==task)&(d["ep"]==ep))
        ix[selected==ep] = rng.choice(candidates,size=int((selected==ep).sum()))
    require(set(np.unique(selected))==set(ids) and np.array_equal(d["ep"][ix],selected), "track coverage")
    return ix


def schedules(d, roots, seed):
    draw = {"source":sample(d,roots,0,48,2*STEPS,BATCH,seed)}
    joint_counts = design83()["continual"]["Joint"][0]
    for n in SHOTS:
        for t in (1,2):
            ix = sample(d,roots,t,n,STEPS,BATCH,seed+100*t+n)
            for mode in MODES:
                draw[f"{n}_{TASKS[t]}_{mode}"] = ix
        draw[f"{n}_Sequential"] = draw[f"{n}_buttons_Transfer"]
        # Match the exact current-task packet subset to the non-replay schedule.
        fruit = draw[f"{n}_fruit_Transfer"]
        buttons = draw[f"{n}_Sequential"]
        draw[f"{n}_Replay_mid"] = np.hstack([sample(d,roots,0,48,STEPS,8,seed+n+301),fruit[:,:16]])
        draw[f"{n}_Replay"] = np.hstack([sample(d,roots,0,48,STEPS,4,seed+n+302),fruit[:,16:20],buttons[:,:16]])
        replay = np.vstack((draw[f"{n}_Replay_mid"],draw[f"{n}_Replay"]))
        rng = np.random.default_rng(seed+n+303)
        joint = np.hstack([rng.permutation(replay[d["task"][replay]==t]).reshape(2*STEPS,m)
                           for t,m in enumerate(joint_counts)])
        require(np.array_equal(np.sort(joint.ravel()),np.sort(replay.ravel())), "unequal joint exposure")
        draw[f"{n}_Joint_mid"],draw[f"{n}_Joint"] = np.split(joint,2)
    require(set(draw)=={stage for stage,_,_ in stages()}, "schedule drift")
    return draw


def model(method, seed):
    import torch
    from actor62 import Motion
    require(method in METHODS,"unknown model")
    torch.manual_seed(seed)
    net = Motion("bc" if method == "BC" else "shared")
    if method == "Split":
        net.inverse = copy.deepcopy(net.control.actor)
    return net


def head(net):
    return net.bc if net.kind == "bc" else net.control.actor


def initialize(method, seed, prior, reset):
    import torch
    net = model(method,seed)
    if prior is not None:
        fresh = copy.deepcopy(head(net).state_dict()) if reset else None
        net.load_state_dict(prior,strict=True)
        if reset:
            head(net).load_state_dict(fresh,strict=True)
    else:
        with torch.no_grad():
            net.tasks.weight[1:].copy_(net.tasks.weight[0].expand(2,-1).clone())
    return net


def objective(net, method, b):
    import torch
    from torch.nn import functional as F
    from actor62 import INPUTS
    from intact import sigreg, gaussian_nll
    require(INPUTS == X.OBS, "causal schema drift")
    mu,logs,z,h = net(**{k:b[k] for k in X.OBS})
    y = b["action"]
    require(mu.shape==y.shape==(len(z),5,14),"packet shape")
    parts = dict(direct=F.smooth_l1_loss(mu,y)+.03*gaussian_nll(mu,logs,y),
                 regularizer=.1*sigreg(z[:,None],projections=32))
    if method in ("Latent","Split"):
        with torch.no_grad():
            target = net.encoder.norm(net.encoder.single(b["future_dino"],b["future_state"]))
        pred = net.control.predict(z[:,None],y[:,None])[:,0]
        parts["forward"] = F.mse_loss(pred,target)
    if method == "Split":
        def visual(x):
            return net.encoder.norm(net.encoder.single(x,torch.zeros_like(b["future_state"])))
        current = visual(b["dino_seq"][:,-1])
        for k in ("future","long"):
            with torch.no_grad():
                future = visual(b[k+"_dino"])
            g = future-current
            inv = net.inverse(torch.cat((z,g,z*g,h),-1))[:,:70].reshape(-1,5,14)
            err = F.smooth_l1_loss(inv,y,reduction="none").mean((1,2))
            mask = b["long_valid"].float() if k=="long" else torch.ones_like(err)
            parts[k+"_inverse"] = .1*(err*mask).sum()/mask.sum().clamp_min(1.)
    return sum(parts.values()),parts


def fingerprint(module):
    h = hashlib.sha256()
    for name,p in module.state_dict().items():
        h.update(name.encode())
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def active(net, method):
    modules = dict(actor=head(net),encoder=net.encoder,goal=net.goal,action_encoder=net.control.action_encoder)
    if method in ("Latent","Split"):
        modules["forward"] = net.control.layers
    if method == "Split":
        modules["inverse"] = net.inverse
    return modules


def train(net, method, data, ix, seed):
    import torch
    torch.manual_seed(seed+1234)
    net.train()
    opt = torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(ix),eta_min=.000025)
    grad,losses = {},{}
    for i,ids in enumerate(ix):
        opt.zero_grad(set_to_none=True)
        batch = {k:v[ids] for k,v in data.items()}
        loss,parts = objective(net,method,batch)
        loss.backward()
        if i==0:
            for name,m in active(net,method).items():
                grad[name] = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
                require(np.isfinite(grad[name]) and grad[name]>0,"missing gradient "+name)
        if i in (0,len(ix)-1):
            losses[str(i)] = {k:float(v.detach()) for k,v in parts.items()}
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
    return dict(gradient=grad,losses=losses)


def paired(delta):
    x = np.asarray(delta,float)
    require(x.shape==(len(SEEDS),12) and np.isfinite(x).all(),"unpaired episodes")
    avg = x.mean(0)
    signs = np.array(list(itertools.product((-1,1),repeat=12)))
    p = np.mean(np.abs(signs@avg)>=abs(avg.sum())-1.e-12)
    boot = np.random.default_rng(83003).choice(avg,size=(20000,12)).mean(1)
    return dict(delta_mm=float(avg.mean()),seed_delta=x.mean(1).tolist(),
                lower=int((avg<0).sum()),higher=int((avg>0).sum()),
                ci=np.quantile(boot,[.025,.975]).tolist(),p=float(p))


def summarize(plan,details):
    panels,continual,tests,means = {},{},{},{}
    def rows(method,stage,task):
        return [details[f"{method}_{s}_{stage}"]["scores"][task] for s in SEEDS]
    def errors(method,stage,task):
        return np.array([r["xyz_mm"] for r in rows(method,stage,task)])
    for method in METHODS:
        for stage,_,_ in stages():
            group = means[f"{method}_{stage}"] = {}
            for task in TASKS:
                group[task] = dict(**X.average(rows(method,stage,task)),
                                   seeds=errors(method,stage,task).mean(1).tolist())
        for n in SHOTS:
            for task in TASKS[1:]:
                label = f"{method}_{n}_{task}"
                panel = panels[label] = {}
                for mode in MODES:
                    pair = means[label+"_"+mode]
                    panel[mode] = dict(target_mm=pair[task]["xyz_mm"],blocks_mm=pair["blocks"]["xyz_mm"])
                panel["block_forgetting_mm"] = (panel["Transfer"]["blocks_mm"]
                                                  -means[method+"_source"]["blocks"]["xyz_mm"])
                a = errors(method,f"{n}_{task}_Transfer",task)
                for mode in ("Scratch","ResetActor"):
                    tests[label+"_Transfer-"+mode] = paired(a-errors(method,f"{n}_{task}_{mode}",task))
                if method in ("Latent","Split"):
                    base = "I00" if method=="Latent" else "Latent"
                    tests[f"{n}_{task}_Transfer_{method}-{base}"] = paired(a-errors(base,f"{n}_{task}_Transfer",task))
            for mode in ("Sequential","Replay","Joint"):
                mid = f"{n}_fruit_Transfer" if mode=="Sequential" else f"{n}_{mode}_mid"
                final = f"{n}_{mode}"
                stages_mm = {stage:{task:float(errors(method,stage,task).mean()) for task in TASKS}
                             for stage in ("source",mid,final)}
                last = stages_mm[final]
                continual[f"{method}_{final}"] = dict(stages_mm=stages_mm,
                    block_drift_mm=last["blocks"]-stages_mm["source"]["blocks"],
                    fruit_drift_mm=last["fruit"]-stages_mm[mid]["fruit"],
                    worst_mm=max(last.values()),macro_mm=float(np.mean(list(last.values()))))
                # Joint sees all tasks at both stages. Its drift is not a forgetting estimate.
                if mode!="Sequential":
                    other = "Sequential" if mode=="Replay" else "Replay"
                    for task in TASKS:
                        delta = errors(method,final,task)-errors(method,f"{n}_{other}",task)
                        tests[f"{method}_{n}_{task}_{mode}-{other}"] = paired(delta)
    X.holm(tests)
    require(len(tests)==88 and len(details)==plan["jobs"],"incomplete comparison family")
    return dict(plan=plan,panels=panels,continual=continual,tests=tests,means=means,details=details)


def execute(out,verify):
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    plan = frozen()
    if verify:
        require(T.read(out/"plan83.json")==plan,"plan drift")
    else:
        out.mkdir(parents=True,exist_ok=False)
        T.write(out/"plan83.json",plan)
    d,norm = normalize(W._read("dev",W.FIELDS))
    holdout,_ = normalize(W._read("val",W.FIELDS),norm)
    val = {name:X.subset(holdout,t,plan["roots"][name]["val"]) for t,name in enumerate(TASKS)}
    del holdout
    tensors = {k:torch.as_tensor(d[k]) for k in (*X.OBS,"action",*AUX)}
    constants = {k:norm[k].tolist() for k in W.NORM}
    if verify:
        require(T.read(out/"norm83.json")==constants,"normalization drift")
    else:
        T.write(out/"norm83.json",constants)
    details,starts = {},{}
    used = 0
    for seed in SEEDS:
        draws = schedules(d,plan["roots"],seed)
        for method in METHODS:
            keep = {}
            for stage,parent,reset in stages():
                key = f"{method}_{seed}_{stage}"
                ix = draws[stage]
                prior = keep[parent] if parent else None
                net = initialize(method,seed if stage=="source" else seed+100000,prior,reset)
                checkpoint,record,predfile = (out/(key+ext) for ext in (".pt",".json",".npz"))
                before = fingerprint(head(net))
                if (parent is None or reset) and method!="BC":
                    match = (seed,stage=="source")
                    require(starts.setdefault(match,before)==before,"Actor initialization drift")
                if parent is not None and not reset:
                    require(before==details[f"{method}_{seed}_{parent}"]["actor_after"],"parent drift")
                identity = dict(stage=stage,method=method,seed=seed,updates=len(ix),parent=parent,
                                actor_before=before,model_before=fingerprint(net),draw=X.schedule_hash(d,ix),
                                samples=np.bincount(d["task"][ix].ravel(),minlength=3).tolist())
                if verify:
                    result = T.read(record)
                    require(all(result[k]==v for k,v in identity.items()),"identity mismatch "+key)
                    require(T.sha(checkpoint)==result["checkpoint"] and T.sha(predfile)==result["prediction"],
                            "file version mismatch "+key)
                    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
                    require(result["actor_after"]==fingerprint(head(net)),"stale Actor "+key)
                    require(set(result["gradient"])==set(active(net,method)) and
                            all(np.isfinite(v) and v>0 for v in result["gradient"].values()),"gradient proof "+key)
                else:
                    learning = train(net,method,tensors,ix,seed)
                    if stage=="source":
                        with torch.no_grad():
                            net.tasks.weight[1:].copy_(net.tasks.weight[0].expand(2,-1).clone())
                    torch.save(net.state_dict(),checkpoint)
                    T.write(predfile,{t:X.prediction(net,val[t]) for t in TASKS})
                    result = dict(**identity,**learning,checkpoint=T.sha(checkpoint),prediction=T.sha(predfile),
                                  actor_after=fingerprint(head(net)))
                    T.write(record,result)
                require(before!=result["actor_after"],"Actor unchanged "+key)
                if stage=="source" or stage.endswith(("_mid","_fruit_Transfer")):
                    keep[stage] = net.state_dict()
                scores = {}
                with np.load(predfile,allow_pickle=False) as saved:
                    require(set(saved.files)==set(TASKS),"prediction coverage")
                    for t in TASKS:
                        pred = saved[t]
                        if verify:
                            np.testing.assert_allclose(X.prediction(net,val[t]),pred,rtol=1.e-5,atol=1.e-6)
                        scores[t] = X.score(val[t],norm,pred)
                        require(scores[t]["episodes"]==plan["roots"][t]["val"],"unmatched episodes")
                details[key] = dict(**result,scores=scores)
                used += len(ix)
                print("replay" if verify else "fit",len(details),"/",plan["jobs"],key,flush=True)
    require(used==plan["updates"] and len(list(out.glob("*.pt")))==plan["jobs"],"budget or coverage")
    summary = summarize(plan,details)
    output = out/"summary83.json"
    if verify:
        require(json.dumps(T.read(output),sort_keys=True)==json.dumps(summary,sort_keys=True,allow_nan=False),
                "summary differs from full replay")
    else:
        T.write(output,summary)
    print("verified" if verify else "saved",T.sha(output),len(details),"models",len(summary["tests"]),"tests")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    execute(args.out,args.verify)
