"""Offline R2 skill transfer on the locked 20 Hz demonstration pilot.

Only MT1 block weights supply prior learning. Their inherited action scale uses
all three training tasks, so source-only performance is NOT strict zero-shot.
Expert motion defines retrospective diagnostic slices, never model inputs.
No object identity, contact, card order, success or robot execution is inferred.

    python -B src/transfer75.py --out runs/<new-id>
    python -B src/transfer75.py --out runs/<same-id> --verify
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import metrics62
import triplet62 as T
import windows62 as W
from triplet62 import require


SOURCE = Path("weights/v055_offline/single0_6201.pt")
RECORD = Path("runs/v055_offline/single0_6201/result.json")
FIXED = {
    "artifacts/v01/norm.json": "9a35f0e3b28ff486acf38162938390f66fcff44cf2f13a6b8720ca97a9665b0f",
    "artifacts/v01/split.json": "edeb4fd0b152b7103dc3b5dc5165968192c5953f9da138545db31b71832776e3",
    "cache/v055_real/complete.json": "4476bf1db9162d3b9c49ed2f77698da72e559b52f219d2c840656e526de58ffd",
    "cache/v055_real/split.json": "d77495deadcd3e3ece4cb5087bdb032fb3db26a877cad58e449bb312669ddc29",
    "cache/v055_real/windows62/dev.npz": "515048249e44bc3ce534f2c52380e4636ea34b72d94b36f0641a1232e3bb8e95",
    "cache/v055_real/windows62/val.npz": "f36b4136892ba870ea7cdaa2ae83c92438869bb5805e502edc6cd5cc433fc898",
    RECORD.as_posix(): "4b508a5f5c7dffdd900ef63750b74fea8fba9297ae2e4311984072b8aa08fbab",
    SOURCE.as_posix(): "4d4a787199dd5a2be7387ef93da231bf5f40e9a978e21425726e0d9d22dedf9d",
}
GROUPS = ("Scratch", "ResetActor", "Transfer")
SIZES = (6, 48)
TARGETS = (1, 2)
SEEDS = (7501, 7502, 7503)
STEPS, BATCH = 180, 32
JOBS = tuple(itertools.product(TARGETS, SIZES, SEEDS, GROUPS))
METRICS = ("xyz_mm", "end_mm", "angle_deg", "jaw")
OBS = ("dino_seq", "state_seq", "valid_seq", "time_seq", "task", "history", "prev_action", "tracking")


def tracks(split, size):
    require(size in SIZES and len(set(split["dev"])) == 48 and len(set(split["val"])) == 12,
            "pilot counts")
    train = set(split["dev"])
    require(train <= set(split["partitions"]["train"]) and
            set(split["val"]) <= set(split["partitions"]["val"]) and
            train.isdisjoint(split["val"]) and
            (train | set(split["val"])).isdisjoint(split["partitions"]["test"]), "split drift")
    bins = [sorted(i for i in train if 6*i//split["n"] == b) for b in range(6)]
    require(all(len(ids)==8 for ids in bins), "unbalanced block of episode IDs")
    rng = np.random.default_rng(75019)
    return sorted(int(i) for ids in bins for i in rng.choice(ids, size//6, replace=False))


def design():
    for name, expected in FIXED.items():
        require(T.sha(Path(name)) == expected, "input drift "+name)
    base = T.read(RECORD)
    require(base["weights"] == T.sha(SOURCE) and base["cache"] == T.sha(T.CACHE/"complete.json")
            and base["task"] == 0 and base["rep"] == "R2" and base["seed"] == 6201
            and base["fw"] and base["inv"] and base["updates"] == 600, "wrong source")
    split = T.split()
    train = {str(t): {str(n): tracks(split[task], n) for n in SIZES} for t, task in enumerate(T.TASKS)}
    val = {str(t): split[task]["val"] for t, task in enumerate(T.TASKS)}
    files = {f: T.sha(Path(__file__).with_name(f)) for f in
             ("intact.py", "actor62.py", "windows62.py", "triplet62.py", "metrics62.py", "transfer75.py")}
    return dict(inputs=FIXED, code=files, train=train, val=val, targets=list(TARGETS), groups=list(GROUPS),
                seeds=list(SEEDS), steps=STEPS, batch=BATCH, jobs=len(JOBS), cpu_threads=4,
                objective="target-only Motion direct action and sigreg, no dynamics updates",
                score="5x2 average XYZ Euclidean mm; seed mean per root, equal weight tracks",
                contrasts="Transfer minus Scratch and ResetActor, both tasks and sizes, one Holm family",
                scope="offline recorded histories; shared training scale, no strict zero-shot")


def subset(data, task, allowed):
    idx = (data["task"] == task) & np.isin(data["ep"], allowed)
    require(set(data["ep"][idx]) == set(allowed) and len(allowed)==len(set(allowed)), "root coverage")
    return {k: data[k][idx] for k in (*OBS, "ep", "t", "s0", "action", "raw")}


def sample(d, seed):
    # Equal probability per track. The held-out motion masks never enter this sampler.
    rng = np.random.default_rng(seed)
    roots = np.unique(d["ep"])
    ix = np.empty((STEPS,BATCH), dtype=np.int64)
    selected = rng.choice(roots, size=ix.shape)
    for ep in roots:
        ix[selected==ep] = rng.choice(np.flatnonzero(d["ep"]==ep), int((selected==ep).sum()))
    require(np.array_equal(d["ep"][ix], selected) and set(np.unique(selected))==set(roots), "sampler")
    return ix


def schedule_hash(d, ix):
    return hashlib.sha256(np.stack([d[k][ix] for k in ("task","ep","t")]).tobytes()).hexdigest()


def motion_masks(s0, history_start, truth):
    """Hand-window masks from validation labels only, with overlapping slices."""
    y = truth.reshape(-1,5,2,7)
    a = s0.reshape(-1,2,7)
    z = (y[:,-1,:,2] - a[:,:,2])*1000
    prev = (a[:,:,2]-history_start.reshape(-1,2,7)[:,:,2])*1000
    shift = (y[:,-1,:,:2]-a[:,:,:2])*1000
    g = y[:,-1,:,6]-a[:,:,6]
    return dict(down=z<=-10, up=z>=10, horizontal=(np.linalg.norm(shift,axis=-1)>=10)&(np.abs(z)<10),
                close=g>=.5, open=g<=-.5, turn=(prev<=-5)&(z>=5))


def score(d, norm, pred):
    """Compare decoder scores with direct position arithmetic from R2 coordinates."""
    require(np.isfinite(pred).all() and pred.shape==(len(d["t"]),5,14), "invalid output")
    rows = metrics62.scores(d,norm,pred)
    rel = (pred.astype(float)*norm["astd"]+norm["am"]).reshape(-1,5,2,7)
    start = d["s0"].astype(float).reshape(-1,2,7)
    truth = d["raw"].astype(float).reshape(-1,5,2,7)
    xyz = np.linalg.norm(start[:,None,:,:3]+rel[...,:3]-truth[...,:3],axis=-1)*1000
    jaw = np.abs(rel[...,6]-truth[...,6])
    for row in rows:
        selected = d["ep"]==row["ep"]
        require(np.isclose(row["xyz_mm"],xyz[selected].mean(),atol=1e-7,rtol=0), "decoder mismatch")
    first = d["state_seq"][:,0]*norm["ss"]+norm["sm"]
    skills = {}
    for name,mask in motion_masks(d["s0"],first,d["raw"]).items():
        by = lambda array: float(array.mean(1)[mask].mean()) if mask.any() else None
        skills[name] = dict(n=int(mask.sum()), xyz_mm=by(xyz), jaw=by(jaw))
    return dict(episodes=[r["ep"] for r in rows], windows=len(pred), skills=skills,
                **{k:[r[k] for r in rows] for k in METRICS})


def paired(delta):
    # Axis order is training seed, then independent validation trajectory.
    delta = np.asarray(delta)
    require(delta.shape == (len(SEEDS),12) and np.isfinite(delta).all(),"missing paired trajectories")
    x = delta.mean(0)
    signs = np.array(list(itertools.product((-1,1),repeat=len(x))))
    p = (np.abs(signs@x) >= abs(x.sum()) - 1.e-12).mean()
    sampled = np.random.default_rng(75020).choice(x,size=(20000,len(x))).mean(1)
    return dict(delta_mm=float(x.mean()), seed_delta=delta.mean(1).tolist(),
                lower=int((x<0).sum()), higher=int((x>0).sum()),
                ci=np.quantile(sampled,[.025,.975]).tolist(), p=float(p))


def holm(rows):
    seen = 0.
    for i,r in enumerate(sorted(rows.values(),key=lambda v:v["p"])):
        seen = max(seen, min(1.,(len(rows)-i)*r["p"]))
        r["holm"] = seen


def init_model(task, group, seed, prior):
    import torch
    from actor62 import Motion
    torch.manual_seed(seed)
    net = Motion()
    if group != "Scratch":
        # Missing Actor keys retain exactly the Scratch initialization.
        actor = {k:v for k,v in net.state_dict().items() if k.startswith("control.actor.")}
        net.load_state_dict(dict(prior, **actor) if group=="ResetActor" else prior, strict=True)
    with torch.no_grad():
        net.tasks.weight[task].copy_(net.tasks.weight[0])
    return net


def actor_hash(net):
    h = hashlib.sha256()
    for p in net.control.actor.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def prediction(net,d):
    import torch
    from actor62 import INPUTS
    require(INPUTS == OBS, "causal schema")
    net.eval()
    with torch.inference_mode():
        result = [net(**{k:torch.as_tensor(d[k][i:i+128]) for k in OBS})[0].numpy()
                  for i in range(0,len(d["t"]),128)]
    return np.concatenate(result)


def adapt(net,d,ix,seed):
    import torch
    x = {k:torch.as_tensor(d[k]) for k in (*OBS,"action")}
    torch.manual_seed(seed+100)
    opt = torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000025)
    start = actor_hash(net)
    grad = {}
    net.train()
    for i,ids in enumerate(ix):
        opt.zero_grad(set_to_none=True)
        loss,_ = net.objective({k:v[ids] for k,v in x.items()}, forward=False, inverse=False)
        loss.backward()
        if i==0:
            for key,m in (("actor",net.control.actor),("encoder",net.encoder),("goal",net.goal)):
                grad[key]=sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
                require(np.isfinite(grad[key]) and grad[key]>0,"missing gradient "+key)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
    require(actor_hash(net)!=start, "unchanged Actor")
    return dict(actor_before=start, actor_after=actor_hash(net), grad_l1=grad,
                draw=schedule_hash(d,ix), updates=len(ix), train_tracks=sorted(map(int,np.unique(d["ep"]))))


def infer_source(val,prior,norm,out):
    # Copy block task embedding to a new token without target gradient updates.
    src = {}
    for t in range(3):
        model = init_model(t,"Transfer",6201,prior)
        pred = prediction(model,val[t])
        src[str(t)] = score(val[t],norm,pred)
        np.save(out/f"source{t}.npy",pred)
    archive = T.read(RECORD)["rows"]
    require(src["0"]["episodes"]==[r["ep"] for r in archive],"historical order")
    np.testing.assert_allclose(src["0"]["xyz_mm"],[r["xyz_mm"] for r in archive],rtol=0,atol=.002)
    return src


def train(out,plan,val,norm):
    import torch
    prior = torch.load(SOURCE,map_location="cpu",weights_only=True)
    data,trainnorm = W.load("dev")
    require(all(np.array_equal(norm[k],trainnorm[k]) for k in norm),"normalization drift")
    src = infer_source(val,prior,norm,out)
    entries = {}
    for t,n,s,g in JOBS:
        key = f"{t}_{n}_{s}_{g}"
        d = subset(data,t,plan["train"][str(t)][str(n)])
        model = init_model(t,g,s,prior)
        row = adapt(model,d,sample(d,s),s)
        checkpoint = out/(key+".pt")
        torch.save(model.state_dict(),checkpoint)
        row["weight"] = T.sha(checkpoint)
        pred = out/(key+".npz")
        np.savez(pred,target=prediction(model,val[t]),old=prediction(model,val[0]))
        row["prediction"] = T.sha(pred)
        T.write(out/(key+".json"),row)
        entries[key] = row
        print("transfer75",len(entries),"/",len(JOBS),key,flush=True)
    return src,entries

def average(rows):
    require(all(r["episodes"]==rows[0]["episodes"] and r["windows"]==rows[0]["windows"] for r in rows),
            "unmatched roots")
    skills = {}
    for key,record in rows[0]["skills"].items():
        count = record["n"]
        require(all(r["skills"][key]["n"]==count for r in rows),"skill denominator")
        skills[key] = dict(n=count, **{k:float(np.mean([r["skills"][key][k] for r in rows])) if count else None
                                     for k in ("xyz_mm","jaw")})
    return dict(windows=rows[0]["windows"],skills=skills,tracks=len(rows[0]["episodes"]),
                **{k:float(np.mean([r[k] for r in rows])) for k in METRICS})


def summarize(out,plan,val,norm,reload_models):
    import torch
    from actor62 import Motion
    source = {}
    tests = {}
    prior = torch.load(SOURCE,map_location="cpu",weights_only=True)
    source_actor = actor_hash(init_model(0,"Transfer",6201,prior))
    for t in range(3):
        a = np.load(out/f"source{t}.npy",allow_pickle=False)
        if reload_models:
            b = prediction(init_model(t,"Transfer",6201,prior),val[t])
            np.testing.assert_allclose(a,b,rtol=1.e-5,atol=1.e-6)
        source[str(t)] = score(val[t],norm,a)
    base = np.array(source["0"]["xyz_mm"])
    summaries = {}
    details = {}
    for t,n in itertools.product(TARGETS,SIZES):
        panel = f"{t}_{n}"
        old_errors, target_errors, rows = {}, {}, {}
        start,draws = {},{}
        for g in GROUPS:
            scores,old = [],[]
            for s in SEEDS:
                key=f"{panel}_{s}_{g}"
                f = T.read(out/(key+".json"))
                checkpoint, pred = out/(key+".pt"), out/(key+".npz")
                require(T.sha(checkpoint)==f["weight"] and T.sha(pred)==f["prediction"],"changed "+key)
                require(f["train_tracks"]==plan["train"][str(t)][str(n)] and f["updates"]==STEPS
                        and draws.setdefault(s,f["draw"])==f["draw"],"unpaired exposure "+key)
                if g=="Transfer":
                    require(f["actor_before"]==source_actor,"transfer version")
                else:
                    require(start.setdefault(s,f["actor_before"])==f["actor_before"],"Actor reset mismatch")
                with np.load(pred,allow_pickle=False) as p:
                    if reload_models:
                        net = Motion()
                        net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
                        require(actor_hash(net)==f["actor_after"],"stale Actor")
                        for task,kind in ((t,"target"),(0,"old")):
                            np.testing.assert_allclose(prediction(net,val[task]),p[kind],rtol=1.e-5,atol=1.e-6)
                    r = score(val[t],norm,p["target"])
                    prev = score(val[0],norm,p["old"])
                require(r["episodes"]==plan["val"][str(t)] and prev["episodes"]==plan["val"]["0"],"val coverage")
                scores.append(r)
                old.append(prev["xyz_mm"])
                details[key]=dict(**f, target=r["xyz_mm"], blocks=prev["xyz_mm"])
            old_errors[g] = np.array(old)
            target_errors[g] = np.array([r["xyz_mm"] for r in scores])
            rows[g] = dict(**average(scores), seeds=target_errors[g].mean(1).tolist(),
                           blocks_mm=float(old_errors[g].mean()))
        for b in ("Scratch","ResetActor"):
            tests[panel+"_Transfer-"+b] = paired(target_errors["Transfer"]-target_errors[b])
        rows["transfer_forgetting_mm"] = float((old_errors["Transfer"]-base).mean())
        rows["transfer_vs_unadapted_mm"] = float((target_errors["Transfer"]-source[str(t)]["xyz_mm"]).mean())
        summaries[panel]=rows
    holm(tests)
    return dict(plan=plan,source={k:average([v]) for k,v in source.items()},source_rows=source,
                panels=summaries,tests=tests,details=details)


def execute(out,verify):
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    plan=design()
    if verify:
        require(T.read(out/"plan75.json")==plan,"frozen transfer plan drift")
    else:
        out.mkdir(parents=True, exist_ok=False)
        T.write(out/"plan75.json",plan)
    data,norm=W.load("val")
    val={t:subset(data,t,plan["val"][str(t)]) for t in range(3)}
    if not verify:
        train(out,plan,val,norm)
    report=summarize(out,plan,val,norm,verify)
    path=out/"summary75.json"
    if verify:
        require(T.read(path)==report,"summary75 readback disagrees with recomputed scores")
        print("verified",T.sha(path),len(report["details"]),"checkpoint replays",flush=True)
    else:
        T.write(path,report)
        print("saved",T.sha(path),len(report["tests"]),"paired contrasts",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    execute(args.out,args.verify)
