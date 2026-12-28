"""V0.5 real-demonstration five-command probes. No robot or simulator connection.

Skill, arm and colour are online pseudo-labels from phase04, not human labels.
Window descriptors describe the first instant only. Changes within the following
five commands are retained. The future commands are supervision only.
"""
import hashlib
import os

import numpy as np

from phase04 import STAGES, COLORS, ARMS, CLOSE, OPEN

SKILLS = (*STAGES, "unknown")
LEVELS = ("single", "motion", "history", "task", "skill")
METHODS = ("bc", "intact")
EPOCHS, BATCH, LR = 8, 256, 3e-4
WIDTHS = dict(scene=24, motion=4*15, history=4*8, task=22, skill=11)


def code(onehot):
    return np.where(onehot.sum(1) > 0, onehot.argmax(1), -1)


def windows(ep, frames, signals, state, grip):
    """Construct lag windows within one trajectory, never in concatenated data."""
    n = len(frames)
    if (not n or not np.array_equal(frames, np.arange(n)*5)
            or signals.shape != (n, 40) or state.shape != (n, 14)
            or grip.shape != (n, 2)):
        raise ValueError("Expected one complete 4 Hz prefix of a trajectory")
    stage = code(signals[:, 24:31])
    stage = np.where(stage >= 0, stage, 7)
    arm = code(signals[:, 34:36])
    color = code(signals[:, 31:34])
    # Rows in increasing time order: t-20, t-15, t-10, t-5, measured at 20 Hz.
    index = np.arange(n)[:, None]+np.arange(-4, 0)[None]
    valid = index >= 0
    lag = np.maximum(index, 0)
    past = np.where(valid[..., None], state[lag]-state[:, None], 0.)
    history = np.where(valid, stage[lag], -1)
    finger = np.where(arm >= 0, grip[np.arange(n), arm.clip(0)], 0.)
    grip_status = np.where(finger >= CLOSE, 1, np.where(finger <= OPEN, 0, 2))
    grip_status = np.where(arm >= 0, grip_status, -1)
    grip_request = np.array([0, 1, 1, 1, 1, 0, 0, -1])[stage]
    # Age of current stage and operating arm, no segment end or final duration.
    start = np.r_[True, (stage[1:] != stage[:-1]) | (arm[1:] != arm[:-1])]
    age = np.arange(n)-np.maximum.accumulate(np.where(start, np.arange(n), 0))
    obs = signals[:, :18].reshape(n, 3, 2, 3)
    picked = np.where((color >= 0)[:, None, None], obs[np.arange(n), color.clip(0)], 0.)
    return dict(episode=np.full(n, ep), frame=frames, skill=stage, color=color, arm=arm,
                grip_both=grip, active_grip=finger, grip_status=grip_status,
                grip_request=grip_request, block=picked[:, 0], paper=picked[:, 1],
                age=age, phase_history=history, history_valid=valid, state_delta=past,
                scene=signals[:, :24], confidence=signals[:, 36:40])


def condition(w, shift=0):
    """Ordered blocks for nested masking. A swap changes colour and both bindings."""
    eye = lambda x,k: np.eye(k+1, dtype=np.float32)[x, :k]  # -1 => masked
    scene = w["scene"]
    motion = np.concatenate((w["state_delta"], w["history_valid"][..., None]), 2)
    history = eye(w["phase_history"], 8)
    c = np.where(w["color"] >= 0, (w["color"]+shift) % 3, -1)
    objects = scene[:, :18].reshape(-1, 3, 2, 3)
    selected = np.where((c >= 0)[:, None, None], objects[np.arange(len(c)), c.clip(0)], 0.)
    b, p = selected[:, 0], selected[:, 1]
    offset = (p[:, :2]-b[:, :2])*(b[:, 2:]*p[:, 2:])
    task = np.column_stack((eye(c, 3), eye(w["arm"], 2), w["active_grip"],
                            eye(w["grip_status"], 3), b, p, offset,
                            w["confidence"][:, 1:4], (c >= 0), (w["arm"] >= 0)))
    skill = np.column_stack((eye(w["skill"], 8), eye(w["grip_request"], 2),
                             np.minimum(w["age"], 20)/20.))
    fields = [scene, motion.reshape(len(c), -1), history.reshape(len(c), -1), task, skill]
    if [f.shape[1] for f in fields] != list(WIDTHS.values()):
        raise ValueError("Incorrect conditioning channel order")
    x = np.column_stack(fields).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid observation")
    return x


def masked(x, level):
    width = sum(list(WIDTHS.values())[:LEVELS.index(level)+1])
    out = x.copy()
    out[:, width:] = 0.
    return out


def coverage(w):
    valid = (w["color"] >= 0) & (w["arm"] >= 0)
    ids = w["episode"]
    return dict(windows=len(ids), episodes=len(np.unique(ids)),
                stages={s:int((w["skill"] == j).sum()) for j,s in enumerate(SKILLS)},
                known_arm=int((w["arm"] >= 0).sum()), known_color=int((w["color"] >= 0).sum()),
                color_arm_paper=int((valid & (w["paper"][:, 2] >= .5)).sum()),
                full_history=int(w["history_valid"].all(axis=1).sum()))


def prepare(d, out, split):
    import torch
    if split not in ("train", "val"):
        raise ValueError("Sealed evaluation")
    ids = d.ids
    frames = d.clock[ids].cpu().numpy()
    state = d.state[ids].cpu().numpy()
    signal = d.x[ids].cpu().numpy()
    grip = (d.state[ids]*d.ss + d.sm)[:, [6, 13]].cpu().numpy()
    sizes = [len(range(0, n-35, 5)) for n in d.lengths]
    if len(frames) != sum(sizes):
        raise ValueError("Unexpected prediction starts")
    tracks = []
    start = 0
    for ep, size in zip(d.episodes, sizes):
        sl = slice(start, start+size)
        tracks.append(windows(ep, frames[sl], signal[sl], state[sl], grip[sl]))
        start += size
    w = {k:np.concatenate([t[k] for t in tracks]) for k in tracks[0]}
    np.savez_compressed(out/f"{split}_windows.npz", **w)
    anchor = d.anchor[ids]
    # Observations.prev interpolates two measured poses, without teacher actions.
    flat = anchor[:, None].expand(-1, 5, -1)
    prev = torch.where((d.clock[ids]>=5)[:, None, None], d.prev(ids), flat)
    return dict(w=w, sizes=sizes, anchor=anchor, flat=flat, prev=prev, y=d.target(ids),
                std=d.std, x=condition(w))


def head(method):
    from torch import nn
    # Identical input, trunk and 384-D bottleneck. Direct BC learns a residual
    # readout while INTACT interprets the bottleneck as a latent goal shift.
    layers = [nn.Linear(384+14+70+sum(WIDTHS.values()), 1024), nn.GELU(),
              nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 384)]
    if method == "bc":
        layers.append(nn.Linear(384, 70))
    elif method != "intact":
        raise ValueError("Unknown decoder")
    return nn.Sequential(*layers)


def predict(net, method, ctrl, z, anchor, prev, context):
    import torch
    motion = (prev-anchor[:, None]).flatten(1)*5
    output = net(torch.cat([z, anchor, motion, context], 1))
    if method == "bc":
        return anchor[:, None] + .2*output.reshape(-1, 5, 14)
    return ctrl.direct(z, z+output, prev)


def fit(tr, va, ctrl, level, method, run, weights):
    import torch
    from torch.nn import functional as F
    from train import seed, amp, optimize, batches, update
    from policy import errors
    seed()
    net = head(method).cuda()
    idx = torch.arange(len(tr["y"]), device="cuda")
    opt, sched = optimize(net, EPOCHS*((len(idx)+BATCH-1)//BATCH), LR)
    key = "flat" if level == "single" else "prev"
    def inputs(d):
        return d["z"], d["anchor"], d[key], torch.from_numpy(masked(d["x"], level)).cuda()
    train_in, val_in = inputs(tr), inputs(va)
    for _ in range(EPOCHS):
        net.train()
        for i in batches(idx, BATCH):
            with amp():
                mu = predict(net, method, ctrl, *(v[i] for v in train_in))
                loss = F.smooth_l1_loss(mu.float(), tr["y"][i])
            update(loss, net, opt, sched)
    net.eval()
    name = level+"_"+method
    torch.save(net.state_dict(), weights/(name+".pt"))

    @torch.no_grad()
    def evaluate(override=None):
        data = val_in if override is None else (*val_in[:3], torch.from_numpy(override).cuda())
        with amp():
            return torch.cat([predict(net, method, ctrl, *batch).float()
                              for batch in zip(*(v.split(512) for v in data))])

    mu = evaluate()
    record = dict(**errors(mu, va["y"], va["std"]), parameters=sum(p.numel() for p in net.parameters()))
    if level in ("task", "skill"):
        w = va["w"]
        paper = w["scene"][:, :18].reshape(-1, 3, 2, 3)[:, :, 1, 2]
        valid = (w["color"] >= 0) & (w["arm"] >= 0) & (paper >= .5).all(1)
        if valid.any():
            sel = torch.as_tensor(valid, device="cuda")
            changes = [evaluate(masked(condition(w, shift), level))[sel] for shift in (1, 2)]
            record["color_swap"] = dict(windows=int(valid.sum()),
                norm_change=float((torch.stack(changes)-mu[sel]).abs().mean()),
                original_mae=float((mu[sel]-va["y"][sel]).abs().mean()),
                swapped_mae=float((torch.stack(changes)-va["y"][sel]).abs().mean()))
        if level == "skill":
            ablated = evaluate(masked(va["x"], "history"))
            record["drop_task_skill_mae"] = float((ablated-va["y"]).abs().mean())
    if not torch.isfinite(mu).all():
        raise FloatingPointError(name)
    print(name, record, flush=True)
    return mu, record


def summarize(pred, va, ids, run):
    from audit import save
    y = va["y"]
    stage = va["w"]["skill"]
    by_window = {k:(p-y).abs().mean((1, 2)).cpu().numpy() for k,p in pred.items()}
    by_stage = {}
    for j, skill in enumerate(SKILLS):
        valid = stage == j
        if valid.any():
            by_stage[skill] = dict(n=int(valid.sum()), **{k:float(e[valid].mean()) for k,e in by_window.items()})
    ends = np.cumsum(va["sizes"])[:-1]
    ep = {k:np.array([chunk.mean(dtype=np.float64) for chunk in np.split(e, ends)])
          for k,e in by_window.items()}
    save(run/"episodes.json", dict(ids=ids, lengths=va["sizes"],
                                   norm_mae={k:v.tolist() for k,v in ep.items()}))
    np.savez_compressed(run/"val_errors.npz", **by_window)
    draw = np.random.default_rng(5050).integers(0, len(ids), (10000, len(ids)))
    pairs = [(lev+"_intact", lev+"_bc") for lev in LEVELS]
    pairs += [(after+"_"+m, before+"_"+m) for m in METHODS for before,after in zip(LEVELS, LEVELS[1:])]
    changes = {}
    for a,b in pairs:
        delta = ep[a]-ep[b]
        changes[a+"_minus_"+b] = dict(mean=float(delta.mean()), wins=int((delta<0).sum()),
            paired95=np.percentile(delta[draw].mean(1), [2.5, 97.5]).tolist())
    return by_stage, changes


def main():
    import torch
    from audit import ROOT, OUT, SEED, load, save
    from extract04 import SPLIT_HASH, partitions
    from features import CACHE
    from fit04 import BASE, Signals
    from goal import freeze_for_goal
    from policy import Agent, restore
    from train import latents, seed
    name = os.environ.get("RUN", "v050_skill")
    if not name.replace("_", "").isalnum():
        raise ValueError("Bad run name")
    run, weights = ROOT/"runs"/name, ROOT/"weights"/name
    if run.exists() or weights.exists():
        raise FileExistsError("Select a fresh run name")
    seed()
    split = partitions()
    source = ROOT/"runs/extract04_20261226_214940"
    if (len(split["train"]) != 361 or len(split["val"]) != 45
            or load(OUT/"norm.json") != load(BASE/"input.json")["norm"]
            or load(source/"index04.json")["split_sha256"] != SPLIT_HASH
            or load(CACHE/"config.json")["split_hash"] != SPLIT_HASH):
        raise ValueError("Inconsistent frozen split or normalization")
    run.mkdir()
    weights.mkdir()
    model = restore(Agent, BASE/"intact")
    freeze_for_goal(model)
    prepared = {}
    for key in ("train", "val"):
        data = Signals(key, source)
        pack = prepare(data, run, key)
        pack["z"] = latents(model, data)[data.ids]
        prepared[key] = pack
        print(key, coverage(pack["w"]), flush=True)
        del data
    tr, va = prepared["train"], prepared["val"]
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    report = dict(task="Offline 5x14 measured-history prediction. No robot commands.",
        source=source.name, encoder_actor=str((BASE/"intact").relative_to(ROOT)),
        split_sha256=SPLIT_HASH, weights_sha256=sha(BASE/"intact/best.pt"),
        norm_sha256=sha(OUT/"norm.json"), seed=SEED, epochs=EPOCHS, batch=BATCH, lr=LR,
        supervision="Only SmoothL1 on normalized next five demonstration actions; fixed final epoch",
        history="4 Hz, past 4 phase pseudo-labels and state deltas. Current pose repeated when no history.",
        levels=LEVELS, methods=METHODS, columns=WIDTHS, grip_status=["open","closed","intermediate"],
        grip_request=["open","close"], unknown_code=-1, skills=SKILLS, arms=ARMS, colors=COLORS,
        caveat="Current skill, arm, color are heuristic online estimates. No future cue or successful-placement label.",
        decoder="Shared frozen INTACT-trained observation encoder. BC bypasses the actor. Both use a 384D bottleneck.",
        coverage={key:coverage(value["w"]) for key,value in prepared.items()}, metrics={})
    predictions = {}
    for level in LEVELS:
        for method in METHODS:
            name = level+"_"+method
            predictions[name], report["metrics"][name] = fit(tr, va, model.control, level, method, run, weights)
    report["by_stage"], report["paired_macro"] = summarize(predictions, va, split["val"], run)
    save(run/"skillfit.json", report)
    print("SKILL50 complete", torch.cuda.max_memory_allocated(), report["paired_macro"]["skill_intact_minus_skill_bc"])


if __name__ == "__main__":
    main()
