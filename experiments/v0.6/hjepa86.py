"""Retrospective red dispatch pilot. No online rollouts, no low-level fitting.

Only archived v055i_screen, split afresh by entire prefix panels. Rank the
eight archived *continuations* by their ex ante first proposals. Even
identical proposals may have different later controllers and consequences.
Only the first control decision (after public step 20) is exposed to policy.
All data following it, object truth and old scores are targets only.
"""
import os
for _thread in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread] = "2"
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import numpy as np

ARCHIVE = Path("runs/v055i_screen")
METHODS = ("BC", "I00", "Latent", "Inv", "Blind", "Fwd", "Split", "Switch")
REPEATS = tuple(range(721, 726))
H = (5, 30, 115, 270)
FITS = ("H0", "NoAction", "HJ")
CONTROLS = ("H0", "NoAction", "Copy", "Permute")
STEPS = 1100
SEED = 86031
SCALE = np.tile([.15, .26, .16, 1., 1., 1., 1.], 2)
Z = 96
REL = 6   # block minus TCP (xyz), original paper minus block (xy), elevation
NAMES = ("red", "whole_bridge", "empty_or_slip")
PRIMARY = "red transfer event by step 290 AND stable released placement steps 266..290"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def save(path, obj):
    s = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if path.exists():
        require(load(path) == json.loads(s), "output drift: " + str(path))
        return
    tmp = path.with_suffix(".partial")
    tmp.write_text(s, encoding="utf8")
    tmp.replace(path)


def panel_split():
    panels = list(range(5))
    random.Random(SEED).shuffle(panels)
    return dict(train=panels[:3], dev=panels[3:4], retrospective=panels[4:])


def roots(i):
    return random.Random(720512).sample(range(88000000, 95000000), 50)[10*i:10*i+10]


def schedule86(jobs):
    indexed, anchors, weights = {}, {}, {}
    for j in jobs:
        k, t, a = j["panel"], j["training"], j["policy"]
        i = int(k[-1])
        require(k == f"fresh{i}" and 0 <= i < 5 and t in REPEATS and a in METHODS
                and j["seeds"] == roots(i) and j["run"] == f"v055i_screen_{a}_{t}_{k}"
                and j["anchor"] == f"v055i_seed{i}_capture" and not j["recovery"]
                and j["task"] == "sort_blocks", "unrecognized archive job")
        tag = (i, t, a)
        require(tag not in indexed, "duplicate continuation")
        origin = tuple(j[v] for v in ("state_sha", "fork_sha", "tx_sha"))
        require(anchors.setdefault(i, origin) == origin, "different physical anchor")
        w = (t, "Split" if a == "Switch" else a)
        require(weights.setdefault(w, j["weights"]) == j["weights"], "different weights")
        indexed[tag] = j
    require(len(indexed) == 200 and len(set(anchors.values())) == 5, "incomplete panels")
    return indexed


def design86():
    indexed = schedule86(load(ARCHIVE/"schedule.json"))
    records = [j["run"]+".json" for j in indexed.values()]
    evidence = load(ARCHIVE/"evidence.json")["inputs"]
    require(set(records) == set(evidence), "incomplete source evidence")
    return dict(inputs=["src/"+x+".py" for x in ("hjepa86", "test_hjepa86", "score65")] +
                [str(ARCHIVE/f) for f in ["schedule.json", "evidence.json"]+sorted(records)],
                split={s:sum(map(roots, p), []) for s, p in panel_split().items()},
                updates=STEPS*len(FITS), steps=STEPS, fits=list(FITS), seed=SEED,
                observations="step 20 DINO, measured TCP history, prior commands, current red mask and visual goal",
                candidates="8 decoded TCP proposals before safety 5x14, no policy, IDs or future inputs",
                horizons=list(H), primary=PRIMARY, tests=["HJ-"+x for x in CONTROLS],
                comparison="10 retrospective roots, five repeated slates, Holm two-sided root sign flips",
                scope="archival continuation ranking only; no new independent confirmation, no execution")


def teacher(views):
    """Fixed, nontrainable visual projection. No proprioception or scores."""
    x = np.asarray(views, np.float32)
    require(x.shape[-2:] == (3, 384), "bad DINO shape")
    return x.reshape(*x.shape[:-2], Z, 12).mean(-1)


def policy_input(z):
    """No array after packet 0 participates, including goals for later colors."""
    robot, prev, views, goal, ids, proposal = [
        np.asarray(z[k][:, 0], np.float32) for k in ("robot", "prev", "views", "goals", "ids", "raw")]
    n = len(robot)
    require(ids.shape == (n, 2) and (ids[:, 0] == 0).all() and np.isin(ids[:, 1], [0,1]).all()
            and (goal[:, 0] == 0).all() and (goal[ids[:, 1] == 0, 1] == 0).all(),
            "only the current red instruction is allowed")
    require(proposal.shape == prev.shape == (n, 5, 14) and robot.shape == (n, 5, 28),
            "bad history or proposal")
    x = np.column_stack((robot.reshape(n,-1), prev.reshape(n,-1), ids[:,1], goal[:,1]))
    act = proposal - prev[:,-1:] * SCALE
    return dict(context=x, z0=teacher(views), action=act.reshape(n,70).astype(np.float32))


def tip(arm):
    """Same +154 mm local X fingertip as sensor65.tcp and score51._tcp."""
    y, z = arm[...,4], arm[...,5]
    ex = np.stack([np.cos(z)*np.cos(y), np.sin(z)*np.cos(y), -np.sin(y)], -1)
    return arm[...,:3] + .154*ex


def center(block):
    quat = block[...,3:7]
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    require((norm > 1.e-8).all(), "invalid object orientation")
    x,y,z,w = np.moveaxis(quat/norm, -1, 0)
    up = np.stack([2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)], -1)
    return block[...,:3] + .020*up


def targets(hand, block, paper, rows):
    """Targets only. Shapes (episode,590,...). labels60.final truncated to red."""
    from score65 import _event
    steps = np.array(H)+19
    tcp, cube = tip(hand), center(block)
    rel = cube - tcp
    gap = np.linalg.norm(rel, axis=-1)
    dz = cube[...,2:3] - cube[:,19:20,2:3]
    to_goal = paper[:,19:20,:2] - cube[...,:2]
    links = np.concatenate((rel, to_goal, dz), axis=-1)
    stop = slice(265,290)
    b = block[:,stop,:3]
    ok = (np.abs(b-paper[:,stop,:3]) < [.08,.12,.04]).all((1,2))
    ok &= (np.linalg.norm(block[:,stop,7:10], axis=-1) < .5).all(1)
    ok &= (np.linalg.norm(b[:,:,None]-b[:,None], axis=-1).max((1,2)) <= .005)
    ok &= ((gap[:,stop] >= .04) & (hand[:,stop,6] > 4.)).all(1)
    held = (dz[...,0] >= .020) & (gap < .040) & (hand[...,6] < 3.2)
    held[:,:20] = False
    labels = []
    for i,r in enumerate(rows):
        p = r["pieces"]["red"]
        evidence = _event(rel[i,:290]*1000, held[i,:290],
                          held[i,:290] & (gap[i,:290] < .025),
                          np.linalg.norm(to_goal[i,:290],axis=-1)*1000)
        labels.append([ok[i] and evidence["event"], r["bridge"], p["empty"] or p["slip"]])
    length = np.linalg.norm(np.diff(tcp[:,19:290],axis=1),axis=-1).sum(1)
    goals = np.concatenate([tcp[:,steps]-tcp[:,19:20], (4.5-hand[:,steps,6:7])/2.6], axis=-1)
    return dict(links=links[:,steps], initial=links[:,19], labels=np.asarray(labels),
                cost=length[:,None], subgoals=goals)


def archive_one(j, evidence, prefixes):
    run = Path("runs") / j["run"]
    source = ARCHIVE/(j["run"]+".json")
    require(sha(source) == evidence[source.name], "old record hash mismatch")
    rec = load(source)
    rows = rec["rows"]
    require(rec["job"] == j["run"] and [r["seed"] for r in rows] == j["seeds"] and
            all(r["training"] == j["training"] and r["group"] == j["policy"] for r in rows),
            "mismatched identifiers")
    for k in ("config.json", "deployed.npz", "state.npz"):
        require(sha(run/k) == rec["source"][k], f"{run}/{k} changed")
    cfg = load(run/"config.json")
    require(cfg["job"] == j and abs(cfg["dt"]-1/30) < 1.e-7, "configuration drift")
    with np.load(run/"deployed.npz", allow_pickle=False) as z:
        buf = {k:z[k] for k in ("robot", "prev", "views", "ids", "goals", "raw")}
        data = policy_input(buf)
        data["future"] = teacher(buf["views"][:,np.array(H)//5])
    with np.load(run/"state.npz", allow_pickle=False) as z:
        arm, obj = z["arm"], z["objects"]
        require(arm.shape == (590,10,14) and obj.shape[:2] == arm.shape[:2], "bad state")
        stamp = tuple(hashlib.sha256(v[:20].tobytes()).hexdigest()
                      for v in (arm, obj, z["commands"], z["request"]))
        require(prefixes.setdefault(j["anchor"], stamp) == stamp, "physical prefix mismatch")
        names = cfg["objects"]
        data.update(targets(arm[:,:,7:].swapaxes(0,1),
                            obj[:,:,names.index("red_brick")].swapaxes(0,1),
                            obj[:,:,names.index("pink_paper")].swapaxes(0,1), rows))
    return data


def read_partition(split, indexed):
    """All arrays have leading dimensions [root, repeated slate, candidate]."""
    evidence = load(ARCHIVE/"evidence.json")["inputs"]
    prefixes, panels = {}, []
    diagnostics = dict(context=0., z0=0.)
    for panel in panel_split()[split]:
        items = [archive_one(indexed[panel,t,m], evidence, prefixes)
                 for t in REPEATS for m in METHODS]
        data = {k: np.stack([r[k] for r in items], axis=1).astype(np.float32).reshape(
                10, 5, 8, *v.shape[1:]) for k,v in items[0].items()}
        require(all(np.isfinite(x).all() for x in data.values()), "nonfinite archive")
        for k in ("context", "z0"):
            # First archived observation is the common decision context. No
            # pooling across slots. Report render drift separately.
            v = data[k]
            diagnostics[k] = max(diagnostics[k], float(abs(v-v[:,:1,:1]).max()))
            if k == "context":
                require(abs(v[...,:211]-v[:,:1,:1,:211]).max() < 1.e-6, "state mismatch")
            v[:] = v[:,:1,:1].copy()
        panels.append(data)
    return {k:np.concatenate([v[k] for v in panels]) for k in panels[0]}, diagnostics


def normalize(train):
    norm = {}
    for k, eps in (("z0",.01), ("context",.001), ("action",1.e-5),
                   ("links",.005), ("subgoals",.005), ("cost",.01)):
        # Common visual coordinate system estimated on training roots only.
        x = train[k] if k != "z0" else np.concatenate(
            [train["z0"][...,None,:], train["future"]], axis=-2)
        axis = (0,1,2)
        if k == "z0":
            axis += (3,)
        norm[k] = x.mean(axis), x.std(axis).clip(min=eps)
    return norm


def scaled(data, norm):
    import torch
    out = {}
    for k,v in data.items():
        if k == "initial":
            continue
        key = "z0" if k == "future" else k
        if key in norm:
            mu, sd = norm[key]
            v = (v-mu)/sd
        out[k] = torch.tensor(v, dtype=torch.float32)
    return out


def model86():
    """All consequence heads consume only the predicted trajectory.

    H0 uses the same policy capacity and unrolled hidden states, trained
    discriminatively with no future representation or relation targets.
    """
    import torch
    from torch import nn

    class Planner(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = nn.Sequential(nn.Linear(215+Z+70,128), nn.SiLU(), nn.Linear(128,Z))
            self.predict = nn.ModuleList([
                nn.Sequential(nn.Linear(2*Z,128), nn.SiLU(), nn.Linear(128,Z))
                for _ in H])
            self.relation = nn.Sequential(nn.Linear(Z,64), nn.SiLU(), nn.Linear(64,REL))
            self.value = nn.Sequential(nn.Linear(Z*len(H),128),nn.SiLU(),nn.Linear(128,4))
            self.adapter = nn.Sequential(nn.Linear(Z*len(H),128),nn.SiLU(),nn.Linear(128,16))

        def readout(self, z):
            v = z.flatten(-2)
            return dict(pred=z, links=self.relation(z), scores=self.value(v),
                        subgoals=self.adapter(v).unflatten(-1,(4,4)))

        def forward(self, context, z0, action, mode="HJ"):
            if mode == "NoAction":
                action = torch.zeros_like(action)
            rep = self.encode(torch.cat((context,z0,action),dim=-1))
            x, seq = z0, []
            for f in self.predict:
                x = x+f(torch.cat((x,rep),dim=-1))
                seq.append(x)
            z = torch.stack(seq, dim=-2)
            if mode == "Copy":
                z = z0.unsqueeze(-2).expand_as(z)
            if mode == "Permute":
                z = z.roll(1, dims=-3)
            return self.readout(z)
    return Planner()


def forward(model, batch, mode):
    return model(batch["context"],batch["z0"],batch["action"],mode)


def cost86(p, b, mode):
    from torch.nn import functional as F
    pred, y = p["scores"], b["labels"]
    loss = F.binary_cross_entropy_with_logits(pred[...,:3],y)
    loss = loss + .25*F.smooth_l1_loss(pred[...,3:], b["cost"])
    # Within-slate paired ranking. No gradient on all-success/all-fail slates.
    diff = pred[...,0,None] - pred[...,None,:,0]
    better = y[...,0,None] > y[...,None,:,0]
    loss = loss + (F.softplus(-diff)*better).sum()/better.sum().clamp(min=1)
    loss = loss + F.smooth_l1_loss(p["subgoals"], b["subgoals"])
    if mode != "H0":
        loss = loss + F.mse_loss(p["pred"], b["future"].detach())
        loss = loss + F.smooth_l1_loss(p["links"], b["links"])
    return loss


def train86(train, mode, steps=STEPS):
    import torch
    torch.manual_seed(SEED)
    model = model86()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    rng = np.random.default_rng(SEED)
    t = {k:v.flatten(0,1) for k,v in train.items()}
    draw = rng.integers(0, len(t["context"]), (steps,12))
    trace = dict(draw=hashlib.sha256(draw.tobytes()).hexdigest(), log=[])
    for i, idx in enumerate(draw):
        b = {k:v[idx] for k,v in t.items()}
        p = forward(model,b,mode)
        loss = cost86(p,b,mode)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        if i == 0:
            trace["gradient"] = {key: float(sum(
                v.grad.norm().item() for v in module.parameters() if v.grad is not None))
                for key,module in model.named_children()}
        opt.step()
        if (i+1)%275 == 0 or i+1 == steps:
            trace["log"].append([i+1,loss.item(),grad.item()])
    return model.eval(), trace


def goal_adapter86(subgoals, norm):
    """Decode right TCP offsets (metres) and increasing absolute closure.

    Shape [...,4,4]. The four rows refer to +5,+30,+115,+270 steps.
    These are low-level targets, never native commands or observed outcomes.
    """
    mu, sd = norm["subgoals"]
    return np.asarray(subgoals)*sd+mu


def paired(a, b):
    require(a.shape == b.shape and a.ndim == 2 and 1 <= len(a) <= 10, "root pairs")
    diff = a.astype(float) - b.astype(float)
    d = diff.mean(1)
    rng = np.random.default_rng(SEED)
    bs = d[rng.integers(len(d),size=(20000,len(d)))].mean(1)
    signs = np.array(list(itertools.product([-1,1],repeat=len(d))))
    return dict(roots=len(d), repeats=a.shape[1], wins=int((diff>0).sum()),
                losses=int((diff<0).sum()), delta=float(d.mean()), per_root=d.tolist(),
                ci95=np.quantile(bs,[.025,.975]).tolist(),
                p=float((abs(signs@d)>=abs(d.sum())-1.e-9).mean()))


def contrasts(records):
    result = {}
    for k in CONTROLS:
        result["HJ-"+k] = paired(records["HJ"],records[k])
    adj = 0.
    for i,v in enumerate(sorted(result.values(),key=lambda x:x["p"])):
        adj = min(1.,max(adj,v["p"]*(len(result)-i)))
        v.update(holm=adj)
    return result


def chosen(x, idx):
    return x[tuple(np.indices(idx.shape))+(idx,)]


def best(scores, priority):
    require(np.isfinite(scores).all() and scores.shape == priority.shape, "scores")
    return np.where(scores == scores.max(-1, keepdims=True), priority, -1.).argmax(-1)


def summarize(y,cost,idx):
    return dict(**{key:int(chosen(y[...,i],idx).sum()) for i,key in enumerate(NAMES)},
                path_mm=float(1000*chosen(cost[...,0],idx).mean()))


def err_mm(x):
    return (np.linalg.norm(x,axis=-1).mean((0,1,2))*1000.).tolist()


def evaluate86(models, norm, data, split):
    """No training on development or retrospective data. Keep raw choices."""
    import torch
    batch = scaled(data,norm)
    a, y, cost = data["action"], data["labels"], data["cost"]
    dups = (a[...,None,:,:] == a[...,:,None,:]).all(-1)
    dups &= np.triu(np.ones((8,8),bool),1)
    red = y[...,0]
    diff = red[...,None,:] != red[...,:,None]
    roots_ = sum(map(roots,panel_split()[split]),[])
    require(a.shape == (len(roots_),5,8,70), "bad paired shape")
    # A common exchangeable priority order: no method or seed enters ties.
    priority = np.random.default_rng(SEED).random(red.shape)
    metrics = dict(n_roots=len(a),n_slates=int(np.prod(a.shape[:2])),
                   n_continuations=red.size,
                   exact_repeat_pairs=int(dups.sum()),repeat_disagreement=int((dups&diff).sum()),
                   slates_with_variation=int((red.min(-1)!=red.max(-1)).sum()),
                   oracle_red=int(red.max(-1).sum()), red_candidates=int(red.sum()),
                   oracle_whole=int(y[...,1].max(-1).sum()),
                   persistence_hand_mm=err_mm((data["initial"][...,None,:]-data["links"])[...,:3]),
                   methods={}, archive={})
    for i,k in enumerate(METHODS):
        metrics["archive"][k] = summarize(y,cost,np.full(red.shape[:2],i,int))
    selected, ix, all_outputs = {}, {}, {}
    for mode in ("H0","HJ","NoAction","Copy","Permute"):
        model = models[mode if mode in FITS else "HJ"]
        with torch.no_grad():
            p = forward(model,batch,mode)
        logits = p["scores"]
        probs = logits[...,:3].sigmoid().numpy()
        scores = logits[...,0].numpy()
        idx = best(scores, priority)
        selected[mode], ix[mode] = chosen(red,idx), idx
        if mode in ("NoAction","Copy"):
            require(np.ptp(scores, axis=-1).max()<1.e-5, "action-independent ranking varied")
        links = p["links"].numpy()*norm["links"][1]+norm["links"][0]
        subgoal = goal_adapter86(p["subgoals"].numpy(),norm)
        path = logits[...,3:].numpy()*norm["cost"][1]+norm["cost"][0]
        d = summarize(y,cost,idx)
        d.update(distribution=dict(zip(METHODS,np.bincount(idx.flatten(),minlength=8).tolist())),
                 brier={k:float(((probs[...,i]-y[...,i])**2).mean()) for i,k in enumerate(NAMES)},
                 path_mae_mm=float(abs(path-cost).mean()*1000),
                 score_span=float(np.ptp(scores,axis=-1).mean()),
                 subgoal_position_mm=err_mm((subgoal-data["subgoals"])[...,:3]),
                 subgoal_closure_mae=abs(subgoal-data["subgoals"])[...,3].mean((0,1,2)).tolist())
        if mode != "H0":
            d.update(dino_mse=((p["pred"]-batch["future"])**2).mean((0,1,2,4)).tolist(),
                     hand_object_mm=err_mm((links-data["links"])[...,:3]),
                     block_paper_mm=err_mm((links-data["links"])[...,3:5]))
        metrics["methods"][mode] = d
        all_outputs[mode] = dict(index=idx.tolist(), probabilities=probs.tolist(),
                                 red_logits=scores.tolist(),path_m=path.tolist(),goals=subgoal.tolist())
    for k in CONTROLS:
        metrics["methods"][k]["different_from_HJ"] = int((ix["HJ"]!=ix[k]).sum())
    metrics["comparisons"] = contrasts(selected)
    ledger = dict(roots=roots_, methods=list(METHODS),repeats=list(REPEATS),
                  labels=y.tolist(), actual_path_m=cost.tolist(), measured_goals=data["subgoals"].tolist(),
                  outputs=all_outputs, priority=priority.tolist())
    return metrics, ledger


def audit_ledger(ledger, metrics):
    """Recount from integer indexing, independently of vectorized evaluation."""
    successes = {}
    for k, result in ledger["outputs"].items():
        counts = np.zeros(3,int)
        red = []
        for i,slates in enumerate(ledger["labels"]):
            red.append([])
            for j,slate in enumerate(slates):
                idx = max(range(len(slate)),key=lambda a:(result["red_logits"][i][j][a],
                                                          ledger["priority"][i][j][a]))
                require(idx == result["index"][i][j], "decision mismatch")
                counts += np.array(slate[idx],int)
                red[i].append(slate[idx][0])
        successes[k] = np.array(red)
        require(all(n == metrics["methods"][k][label] for n,label in zip(counts,NAMES)),
                "selected counts mismatch")
    require(contrasts(successes) == metrics["comparisons"], "comparison mismatch")


def run(out, verify):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(out.resolve().parent == Path("runs").resolve() and out.name.startswith("v06_"),
            "dedicated v06_ output directory required")
    if verify:
        require((out/"summary86.json").exists(), "missing summary")
    out.mkdir(exist_ok=True)
    plan = design86()
    schedule = schedule86(load(ARCHIVE/"schedule.json"))
    manifest = {p:sha(Path(p)) for p in plan["inputs"]}
    before = dict(plan=plan,manifest=manifest)
    if verify:
        require(load(out/"protocol86.json") == before, "frozen inputs mismatch")
    else:
        save(out/"protocol86.json",before)
    train, drift = read_partition("train",schedule)
    norm = normalize(train)
    batch = scaled(train,norm)
    summary = dict(protocol=sha(out/"protocol86.json"),split=plan["split"],primary=PRIMARY,
                   horizons=list(H),updates=plan["updates"],training={},train_drift=drift,
                   torch=str(torch.__version__),train_continuations=int(train["labels"][...,0].size),
                   scope=plan["scope"])
    models = {}
    for mode in FITS:
        path = out/(mode+".pt")
        if not (path.exists() or verify):
            model, trace = train86(batch,mode)
            tmp = path.with_suffix(".partial")
            torch.save(dict(state=model.state_dict(),trace=trace,mode=mode,
                            protocol=summary["protocol"],norm={k:[torch.as_tensor(x) for x in v]
                            for k,v in norm.items()}), tmp)
            tmp.replace(path)
        chk = torch.load(path, map_location="cpu",weights_only=True)
        require(chk["protocol"] == summary["protocol"] and chk["mode"] == mode and
                chk["trace"]["log"][-1][0] == STEPS,"checkpoint drift")
        for k in norm:
            np.testing.assert_array_equal(norm[k],np.array([x.numpy() for x in chk["norm"][k]]))
        model = model86()
        model.load_state_dict(chk["state"])
        models[mode] = model.eval()
        summary["training"][mode] = dict(sha=sha(path),**chk["trace"])
        print("frozen", mode, sha(path)[:12], flush=True)
    require(len({v["draw"] for v in summary["training"].values()}) == 1, "sample mismatch")
    if verify:
        require(load(out/"frozen86.json") == summary["training"], "changed weights")
    else:
        save(out/"frozen86.json",summary["training"])
    for split in ("dev","retrospective"):
        data, drift = read_partition(split,schedule)
        metrics, ledger = evaluate86(models, norm, data, split)
        log = out/(split+".json")
        if verify:
            require(load(log) == ledger, "archival replay changed")
        else:
            save(log,ledger)
        audit_ledger(load(log),metrics)
        summary[split] = dict(ledger=sha(log),observation_spread=drift,**metrics)
        print(split,{k:v["red"] for k,v in metrics["methods"].items()},flush=True)
    save(out/"summary86.json",summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    run(args.out,args.verify)
