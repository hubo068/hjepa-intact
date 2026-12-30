"""Bounded PushT mechanism study. Offline, given-goal predictions only.

Each held clip supplies a start image, an externally specified image at +25
and pre-start actions. No subsequent expert action is fed into Direct.
Prediction error here is not PushT environment success.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np


SEED = 3072
STEPS = 128
BATCH = 8
MAX_PER_EPISODE = 8
MODULES = ("encoder", "projector", "predictor", "pred_proj", "action_encoder", "intent_actor")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def protocol():
    return dict(seed=SEED, updates=STEPS, batch=BATCH, val_per_episode=MAX_PER_EPISODE,
                frame_stride=5, observation_count=8, transitions=7, direct_blocks=5,
                action_dim=2, goal_frame_offset=25, normalizer="training trajectories only, ddof=1",
                optimizer="AdamW lr 0.0005, wd 0.001, clip 1, constant",
                precision="bf16 mixed training, fp32 evaluation, math SDPA",
                metric="mean normalized absolute error, equal trajectory weighting",
                scope="PushT given-goal offline mechanism pilot; no environment score")


def schedule(train, val, episode):
    train = np.asarray(train, dtype=np.int64)
    val = np.asarray(val, dtype=np.int64)
    episode = np.asarray(episode).reshape(-1)
    for subset in (train, val):
        require(subset.ndim == 1 and len(subset) and len(np.unique(subset)) == len(subset),
                "empty or duplicated split")
        require(subset.min() >= 0 and subset.max() < len(episode), "invalid clip")
    require(not np.intersect1d(episode[train], episode[val]).size, "overlapping trajectories")
    rng = np.random.default_rng(SEED)
    # Fixed budget. Complete shuffled passes first if the dataset is small.
    n = STEPS * BATCH
    draw = np.concatenate([rng.permutation(train) for _ in range((n+len(train)-1)//len(train))])
    picks = []
    for e in np.unique(episode[val]):
        rows = np.sort(val[episode[val] == e])
        ids = np.linspace(0, len(rows)-1, min(len(rows), MAX_PER_EPISODE), dtype=int)
        picks.append(rows[ids])
    return draw[:n].reshape(STEPS, BATCH), np.concatenate(picks)


def other_goal(episode):
    """Take goal images from the next complete trajectory, never a future action."""
    keys, ids = np.unique(episode, return_inverse=True)
    if len(keys) < 2:
        return None
    idx = np.empty(len(episode), dtype=np.int64)
    for i in range(len(keys)):
        own = np.flatnonzero(ids == i)
        other = np.flatnonzero(ids == (i+1) % len(keys))
        idx[own] = other[np.arange(len(own)) % len(other)]
    require((ids != ids[idx]).all(), "same episode negative control")
    return idx


def tensor(x, device):
    import torch
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)


def pixels(x, device):
    import torch.nn.functional as F
    shape = x.shape
    require(x.dtype == np.uint8 and x.ndim == 5 and shape[2] == 3, "RGB clip shape")
    img = tensor(x, device).flatten(0, 1) / 255.
    mean = img.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = img.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    img = (img - mean) / std
    if shape[-2:] != (224, 224):
        img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False,
                            antialias=True)
    return img.view(shape[0], shape[1], 3, 224, 224)


def inputs(b, device):
    n = len(b["images"])
    require(b["images"].shape[1] == 8, "need 8 observations")
    a, p = [np.asarray(b[k]) for k in ("actions", "prev")]
    require(a.shape == p.shape == (n, 7, 5, 2), "seven full action pairs required")
    require(np.isfinite(a).all() and np.isfinite(p).all(), "invalid action pair")
    np.testing.assert_array_equal(p[:, 1:], a[:, :-1])
    return (pixels(b["images"], device), tensor(a, device).flatten(2),
            tensor(p, device).flatten(2))


def gradient_sample(model):
    import torch
    values = {}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            values[name] = p.grad.detach().float().norm()
    require(len(values) > 0, "detached loss")
    numeric = torch.stack(list(values.values())).cpu().tolist()
    require(np.isfinite(numeric).all(), "nonfinite gradient")
    return dict(zip(values, numeric))


def gradient_report(model, samples):
    params = {k: p.numel() for k, p in model.named_parameters() if p.requires_grad}
    groups = {}
    for key in MODULES:
        names = [k for k in params if k.startswith(key+".")]
        missing = [k for k in names if not any(s.get(k, 0.) > 0 for s in samples)]
        g = [float(np.linalg.norm([s.get(k, 0.) for k in names])) for s in samples]
        require(max(g) > 0, "no gradient observed in "+key)
        groups[key] = dict(params=sum(params[k] for k in names), l2=g,
                           tensors=len(names), no_nonzero_gradient=missing)
    return groups


def fit(model, d, draw, device):
    import torch
    from pusht90 import batch
    from original90 import objective90
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    logs, probes = [], []
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step, ids in enumerate(draw, 1):
        x, a, p = inputs(batch(d, ids), device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.encode({"pixels": x})["emb"]
            require(tuple(z.shape) == (BATCH, 8, 192), "encoder/projector shape")
            loss, metrics = objective90(model, z, a, p)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step in {1, 32, 64, 96, len(draw)}:
            probes.append(gradient_sample(model))
            logs.append(dict(step=step, loss=float(loss.detach()), pre_clip=float(norm),
                             metrics={k:float(v.detach()) for k, v in metrics.items()}))
            print("PushT", step, logs[-1]["loss"], flush=True)
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    return dict(steps=len(draw), draw_sha256=hashlib.sha256(draw.tobytes()).hexdigest(),
                gradients=gradient_report(model, probes), log=logs,
                seconds=elapsed, clips_per_second=len(draw)*BATCH/elapsed,
                peak_allocated_mb=torch.cuda.max_memory_allocated()/1e6,
                params=sum(p.numel() for p in model.parameters() if p.requires_grad))


def predict(model, d, picks, device):
    import torch
    from pusht90 import batch
    from original90 import direct90
    model.eval()
    episodes = np.asarray(d["episode"]).reshape(-1)[picks]
    other = other_goal(episodes)
    records = []
    with torch.inference_mode():
        for pos in range(0, len(picks), BATCH):
            idx = slice(pos, pos+BATCH)
            b = batch(d, picks[idx])
            np.testing.assert_array_equal(b["episode"], episodes[idx])
            # No encoder call on intermediate images. The target action tensor
            # is accessed only after each deployment plan has been generated.
            obs = pixels(b["images"][:, [0, 5]], device)
            embeddings = model.encode({"pixels": obs})["emb"]
            start, goal = embeddings.unbind(1)
            prev = tensor(b["prev"][:, 0], device).flatten(1)
            item = {}
            for mode in ("normal", "copy"):
                plan, states = direct90(model, start, goal, prev, mode=mode)
                require(plan.shape == (len(obs), 5, 10) and states.shape == (len(obs), 5, 192),
                        "full Direct horizon not returned")
                item[mode] = plan.cpu().numpy()
            np.testing.assert_allclose(item["normal"][:, 0], item["copy"][:, 0], atol=1e-6, rtol=0)
            if other is not None:
                images = batch(d, picks[other[idx]])["images"][:, 5:6]
                wrong = model.encode({"pixels": pixels(images, device)})["emb"][:, 0]
                plan, _ = direct90(model, start, wrong, prev, mode="normal")
                item["other_goal"] = plan.cpu().numpy()
                item["other_id"] = picks[other[idx]]
            item.update(target=b["actions"][:, :5].reshape(-1, 5, 10), episode=episodes[idx],
                        step=b["step"], start=picks[idx])
            records.append(item)
    return {key:np.concatenate([row[key] for row in records]) for key in records[0]}


def score(r):
    episodes = r["episode"]
    unique = np.unique(episodes)
    y = r["target"].astype(float)
    require(y.shape == (len(episodes), 5, 10), "target shape")
    require(len(np.unique(r["start"])) == len(y), "duplicate val sample")
    require(all(np.isfinite(v).all() for v in r.values()), "invalid replay")
    def by_episode(x):
        return np.stack([x[episodes == key].mean(axis=0) for key in unique])
    def mae(a, b):
        return by_episode(np.abs(a-b).mean(-1))
    methods = {}
    for name in ("normal", "copy", "other_goal"):
        if name not in r:
            continue
        require(r[name].shape == y.shape, "prediction shape")
        error = mae(r[name], y)
        methods[name] = dict(block_mae=error.mean(0).tolist(), mae=float(error.mean()),
                             per_trajectory=error.mean(1).tolist())
    movement = mae(r["normal"], r["copy"]).mean(0)
    require(movement[0] < 1e-6, "first block changed under recurrence ablation")
    diff = mae(r["normal"],y)[:, 1:].mean(1)-mae(r["copy"],y)[:, 1:].mean(1)
    rng = np.random.default_rng(SEED+1)
    ci = None
    if len(diff) >= 2:
        draws = rng.integers(0, len(diff), size=(20000, len(diff)))
        ci = np.quantile(diff[draws].mean(1), [.025, .975]).tolist()
    return dict(trajectories=unique.tolist(), windows=len(episodes),
                cross_trajectory_control="other_goal" in methods,
                comparison="Normal minus Copy MAE over blocks 2..5; descriptive only",
                methods=methods, plan_change_by_block=movement.tolist(),
                delta_blocks_2_5=float(diff.mean()), interval95_trajectories=ci,
                per_trajectory_delta=diff.tolist(), better=int((diff<0).sum()),
                worse=int((diff>0).sum()), tied=int((diff==0).sum()))


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import pusht90
    from original90 import build90
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "bf16 CUDA required")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    d = pusht90.load(args.data)
    train, val = [pusht90.indices(d,k) for k in ("train","val")]
    draw, picks = schedule(train, val, d["episode"])
    model = build90(10, vision=True).cuda()
    folder = args.out
    ckpt, pred, report = (folder/name for name in ("model.pt","plan_predictions.npz","summary.json"))
    if args.smoke:
        record = fit(model, d, draw[:1], "cuda")
        print("smoke", json.dumps(record, allow_nan=False), flush=True)
        return
    meta = dict(protocol=protocol(), source=digest(args.data), train_windows=len(train),
                train_trajectories=len(np.unique(np.asarray(d["episode"])[train])),
                eligible_val_windows=len(val), torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    if args.verify:
        old = json.loads(report.read_text(encoding="utf8"))
        require(old["metadata"] == meta and old["weight_sha256"] == digest(ckpt)
                and old["prediction_sha256"] == digest(pred), "artifacts changed")
        require(old["fit"]["draw_sha256"] == hashlib.sha256(draw.tobytes()).hexdigest(), "draw drift")
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True),strict=True)
        replay = predict(model, d, picks, "cuda")
        with np.load(pred, allow_pickle=False) as saved:
            require(set(replay)==set(saved.files), "different replay methods")
            for key,value in replay.items():
                np.testing.assert_array_equal(value,saved[key],err_msg=key)
        require(score(replay)==old["validation"], "summary mismatch")
        print("verified",digest(report),flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(p.exists() for p in (ckpt,pred,report)), "preserve existing run")
    record = fit(model, d, draw, "cuda")
    with ckpt.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    results = predict(model, d, picks, "cuda")
    with pred.open("xb") as stream:
        np.savez_compressed(stream, **results)
    summary = dict(metadata=meta,fit=record,validation=score(results),weight_sha256=digest(ckpt),
                   prediction_sha256=digest(pred))
    with report.open("x",encoding="utf8") as stream:
        json.dump(summary,stream,allow_nan=False,sort_keys=True,indent=2)
    print("saved",digest(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--verify",action="store_true")
    run(p.parse_args())
