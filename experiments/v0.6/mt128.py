"""V0.6 shared dynamics on recorded 20 Hz windows. No test data or policy truth.

Training uses transfer83's locked data and visual-only inverse objective.
Validation reopens each checkpoint and each raw prediction file on CPU.
A task-specific model never scores a different task in the primary comparison.
"""
import copy
import json
from pathlib import Path
import time

import numpy as np

import transfer83 as old
from transfer83 import X, W, T, require, TASKS

SEEDS = (12801, 12802)
SHOTS = (6, 48)
KINDS = {"MT1": "shared", "MT2": "separate", "MT3": "shared", "MT4": "adapt"}
STEPS = 180
BATCH = 8
CODE = ("mt128", "test_mt128", "transfer83", "transfer75", "actor62", "intact",
        "windows62", "triplet62", "metrics62")


def design():
    return dict(inputs=sorted([*old.LOCKS, *["src/" + v + ".py" for v in CODE]]),
                seeds=list(SEEDS), shots=list(SHOTS), tasks=list(TASKS),
                jobs=19*len(SEEDS), updates=15*STEPS*len(SEEDS), batch_per_task=BATCH,
                steps=STEPS, steps_per_adaptation=STEPS//2, groups=list(KINDS),
                unit="12 validation episodes per task. Seed average within episode.",
                primary="xyz_mm lower. MT2/3/4 minus MT1, both sizes and all tasks, "
                        "18 two-sided sign flips, Holm 0.05. Other deltas descriptive.",
                exposures="Same task packet draws for 180 updates, MT1 8 examples, MT2-4 3x8. "
                          "48 block episodes, 6 or 48 fruit and button episodes.",
                schedule="MT3 starts a fresh optimizer at each adaptation stage. From block MT1 "
                         "compare fruit then buttons vs replay [8,16,0] then [4,4,16], 24 per update.",
                objective="transfer83 Split. Shared Forward + independent auxiliary visual inverse. "
                          "Motion MT4 has task residuals in the intent, no expert skill IDs.",
                control="Task token, operational history only. No card or trigger label.",
                optimizer="AdamW .00015 cosine to .000025, decay .01, clip 1; no selection.",
                scale="Block-only R2 statistics and V01 state; recorded command proxy at 20 Hz.")


def freeze():
    d = design()
    for k,v in old.LOCKS.items():
        require(T.sha(Path(k)) == v, "frozen input drift " + k)
    split = T.split()
    roots = {short: {"val": sorted(split[name]["val"]),
                     **{str(n): X.tracks(split[name], n) for n in SHOTS}}
             for name, short in zip(T.TASKS, TASKS)}
    d.update(roots=roots, hashes={k:T.sha(Path(k)) for k in d["inputs"]})
    return d


def key(seed, shots, group, task):
    require(group in KINDS and seed in SEEDS and shots in SHOTS and task in (0,1,2), "job")
    if group == "MT1" and task == 0:
        return f"{seed}_blocks"
    return f"{seed}_{shots}_{group}" + (f"_{task}" if group == "MT1" else "")


def jobs(data, roots, seed):
    # Parent is an immutable weight file. Shared heads are seeded identically.
    def sample(t, n):
        return old.sample(data, roots, t, n, STEPS, BATCH, seed+100*t+n)
    blocks = sample(0, 48)
    source = key(seed,48,"MT1",0)
    yield source, "MT1", (0,), blocks, None
    for n in SHOTS:
        xs = [blocks, sample(1,n), sample(2,n)]
        for t in (1,2):
            yield key(seed,n,"MT1",t), "MT1", (t,), xs[t], None
        for group in ("MT2", "MT3", "MT4"):
            yield key(seed,n,group,0), group, (0,1,2), np.hstack(xs), None
        # Exactly the same current-task subset across adaptation conditions.
        def take(t,count,tag):
            return old.sample(data, roots, t, 48 if t==0 else n, STEPS//2, count, seed+n+tag)
        fruit, buttons = take(1,24,500), take(2,24,600)
        for regime,mid,final in (
                ("Sequential", fruit, buttons),
                ("Replay", np.hstack([take(0,8,700), fruit[:,:16]]),
                 np.hstack([take(0,4,800), fruit[:,16:20], buttons[:,:16]]))):
            tag=f"{seed}_{n}_{regime}"
            yield tag+"_mid", "MT3", (0,1,2), mid, source
            yield tag, "MT3", (0,1,2), final, tag+"_mid"


def model(seed, group):
    import torch
    from actor62 import Motion
    torch.manual_seed(seed)
    m = Motion(KINDS[group])
    m.inverse = copy.deepcopy(m.control.actor)
    # Equal initial task tokens. Avoid a source model with arbitrary untrained tokens.
    with torch.no_grad():
        m.tasks.weight[1:].copy_(m.tasks.weight[0].expand(2,-1).clone())
    return m


def read_checkpoint(out, name, seed, group, sha):
    import torch
    p = Path(out)/(name+".pt")
    require(p.stem==name and p.parent==Path(out) and T.sha(p)==sha, "checkpoint drift")
    net = model(seed,group)
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    return net.eval()


def active(net, group):
    modules = old.active(net, "Split")
    if group == "MT2":
        modules.update(fruit_actor=net.more[0],button_actor=net.more[1])
    if group == "MT4":
        modules.update({f"adapter_{i}":m for i,m in enumerate(net.residual)})
    return modules


def train(net, group, tensors, ix, seed):
    import torch
    torch.manual_seed(seed+1234)
    opt = torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(ix),eta_min=.000025)
    net.train()
    grads, losses = {}, {}
    start = time.monotonic()
    for i,row in enumerate(ix):
        opt.zero_grad(set_to_none=True)
        b = {k:t[row] for k,t in tensors.items()}
        loss, parts = old.objective(net, "Split", b)
        loss.backward()
        if i == 0:
            for k,m in active(net, group).items():
                grad = sum(p.grad.detach().abs().sum() for p in m.parameters() if p.grad is not None)
                grads[k] = float(grad)
                require(np.isfinite(grads[k]) and grads[k]>0, "no gradient "+k)
        if i in (0,len(ix)-1):
            losses[str(i)] = {k:float(v.detach()) for k,v in parts.items()}
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
    if next(net.parameters()).is_cuda:
        torch.cuda.synchronize(next(net.parameters()).device)
    return dict(seconds=time.monotonic()-start,gradient=grads,losses=losses)


def load_data():
    train = W._read("dev",W.FIELDS)
    first = (train["task"]==0)&(train["t"]==5)
    require(int(first.sum())==48,"expected 48 training-block anchors")
    # Use one real training wrist pair close to the coordinate-wise median.
    # Retain its actual orientation to avoid averaging across Euler branch cuts.
    a = train["history"][first,0]
    i = np.linalg.norm(a-np.median(a,axis=0),axis=1).argmin()
    anchor = a[i].astype(float).tolist()
    d,norm = old.normalize(train)
    return d,norm,dict(anchor=anchor,**{k:norm[k].tolist() for k in W.NORM})


def clean_model(seed, group, parent, previous, out):
    if parent is None:
        return model(seed,group)
    p = previous[parent]
    return read_checkpoint(out,parent,seed,p["group"],p["sha"])


def identity(seed, group, targets, d, net, parent, ix):
    return dict(seed=seed,group=group,tasks=[TASKS[i] for i in targets],parent=parent,
                updates=len(ix),parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                model_before=old.fingerprint(net),actor_before=old.fingerprint(net.control.actor),
                draw=X.schedule_hash(d,ix), samples=np.bincount(d["task"][ix].ravel(),minlength=3).tolist())


def fit(out, device):
    import torch
    out = Path(out)
    plan = freeze()
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()), "refuse to overwrite an existing fit")
    d,norm,constants = load_data()
    T.write(out/"design.json",plan)
    T.write(out/"norm.json",constants)
    data = {k:torch.as_tensor(d[k],device=device) for k in (*X.OBS, "action", *old.AUX)}
    details = {}
    for seed in SEEDS:
        for name,group,targets,ix,parent in jobs(d,plan["roots"],seed):
            net = clean_model(seed,group,parent,details,out)
            info = identity(seed,group,targets,d,net,parent,ix)
            result = train(net.to(device),group,data,ix,seed)
            net = net.cpu()
            path = out/(name+".pt")
            with path.open("xb") as f:
                torch.save(net.state_dict(),f)
            result.update(**info,actor_after=old.fingerprint(net.control.actor),sha=T.sha(path))
            require(result["actor_after"]!=result["actor_before"],"Actor unchanged")
            details[name] = result
            T.write(out/(name+".json"),result)
            print("FIT",name,len(details),"/",plan["jobs"],flush=True)
    require(len(details)==plan["jobs"] and sum(x["updates"] for x in details.values())==plan["updates"],
            "training coverage")
    log = dict(models=details,norm=T.sha(out/"norm.json"),design=T.sha(out/"design.json"),
               updates=plan["updates"])
    T.write(out/"fit.json",log)
    return dict(**log,manifest=T.sha(out/"fit.json"))


def summarize(details):
    tests, means, continual = {}, {}, {}
    def scores(name,t,k="xyz_mm"):
        return np.asarray(details[name]["scores"][t][k], float)
    for n in SHOTS:
        panel = means[str(n)] = {}
        for group in KINDS:
            row = panel[group] = {}
            for i,t in enumerate(TASKS):
                tags = [key(s,n,group,i) for s in SEEDS]
                row[t] = {k:float(np.mean([scores(tag,t,k) for tag in tags])) for k in X.METRICS}
                a = np.stack([scores(tag,t) for tag in tags])
                row[t]["seed_mm"] = a.mean(1).tolist()
                if group!="MT1":
                    b = np.stack([scores(key(s,n,"MT1",i),t) for s in SEEDS])
                    tests[f"{n}_{group}-MT1_{t}"] = old.paired(a-b)
            v = [row[t]["xyz_mm"] for t in TASKS]
            row.update(macro_mm=float(np.mean(v)),worst_mm=max(v))
        for regime in ("Sequential","Replay"):
            def stages(stage):
                return {t:float(np.mean([scores(stage(s),t) for s in SEEDS])) for t in TASKS}
            source = panel["MT1"]["blocks"]["xyz_mm"]
            mid = stages(lambda s:f"{s}_{n}_{regime}_mid")
            final = stages(lambda s:f"{s}_{n}_{regime}")
            continual[f"{n}_{regime}"] = dict(source_mm=source,mid_mm=mid,final_mm=final,
                    block_drift_mm=final["blocks"]-source,fruit_drift_mm=final["fruit"]-mid["fruit"],
                    block_on_buttons_mm=final["blocks"]-mid["blocks"])
    X.holm(tests)
    require(len(tests)==18,"family coverage")
    return dict(tests=tests,means=means,continual=continual)


def verify(out):
    """Recompute from raw causal windows, reopening the final checkpoints via CPU."""
    import torch
    out = Path(out)
    plan = freeze()
    log = T.read(out/"fit.json")
    require(T.read(out/"design.json")==plan and log["design"]==T.sha(out/"design.json"),"plan drift")
    d,norm,constants = load_data()
    require(T.read(out/"norm.json")==constants and T.sha(out/"norm.json")==log["norm"],"normalization")
    holdout,_ = old.normalize(W._read("val",W.FIELDS),norm)
    val = {t:X.subset(holdout,i,plan["roots"][t]["val"]) for i,t in enumerate(TASKS)}
    details = {}
    for seed in SEEDS:
        for name,group,targets,ix,parent in jobs(d,plan["roots"],seed):
            prior = clean_model(seed,group,parent,log["models"],out)
            meta = identity(seed,group,targets,d,prior,parent,ix)
            record = T.read(out/(name+".json"))
            require(record==log["models"][name] and all(record[k]==v for k,v in meta.items()),
                    "identity drift "+name)
            if parent is None:
                ref = log["models"][key(seed,48,"MT1",0)]
                require(meta["actor_before"]==ref["actor_before"],"initialization")
            net = read_checkpoint(out,name,seed,group,record["sha"])
            require(old.fingerprint(net.control.actor)==record["actor_after"]!=record["actor_before"],
                    "actor unchanged or wrong")
            require(set(record["gradient"])==set(active(net,group)) and
                    all(v>0 and np.isfinite(v) for v in record["gradient"].values()),"missing gradient")
            scores = {}
            for t in meta["tasks"]:
                pred = X.prediction(net,val[t])
                score = scores[t] = X.score(val[t],norm,pred)
                require(score["episodes"]==plan["roots"][t]["val"],"pairing order")
                score["output_sha"] = __import__("hashlib").sha256(pred.tobytes()).hexdigest()
                if group!="MT1":
                    alternate = dict(val[t], task=(val[t]["task"]+1)%3)
                    alt = X.prediction(net,{k:v[:32] for k,v in alternate.items()})
                    diff = ((alt-pred[:32])*norm["astd"]).reshape(-1,5,2,7)[...,:3]
                    score["token_delta_mm"] = float(np.linalg.norm(diff,axis=-1).mean()*1000.)
            details[name] = dict(scores=scores,sha=record["sha"])
    require(len(details)==len(log["models"])==len(list(out.glob("*.pt")))==plan["jobs"]
            and log["updates"]==plan["updates"]==sum(v["updates"] for v in log["models"].values()),
            "replay coverage")
    return dict(**summarize(details),details=details,manifest=T.sha(out/"fit.json"),
                updates=plan["updates"],jobs=plan["jobs"],roots=plan["roots"])
