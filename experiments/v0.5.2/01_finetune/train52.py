"""V0.5.2 paired fine-tuning of the V0.5 skill head and INTACT actor.

Use only the approved train/val partitions. The simulator cache is generated
separately and must have disjoint layout groups. No simulator is launched here.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
from skillfit50 import SKILLS, head, predict

FIELDS = ("z", "anchor", "prev", "x", "y")
SHAPES = ((384,), (14,), (5, 14), (149,), (5, 14))
UNFREEZE = dict(T0=(), T1=("head",), T2=("actor",), T3=("head", "actor"),
                T4=("head", "actor", "action_encoder"), BC0=(), BC=("head",))
RATES = dict(head=1e-4, actor=1e-5, action_encoder=3e-6)
SEEDS = (601, 602, 603)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def load52(ctrl, path):
    """Restore the three deployable modules jointly, replacing any previous actor."""
    import torch
    device = next(ctrl.parameters()).device
    d = torch.load(path, weights_only=True, map_location=device)
    method = d["method"]
    if (d.get("version") != "0.5.2" or d["group"] not in UNFREEZE
            or method != ("bc" if d["group"].startswith("BC") else "intact")):
        raise ValueError("Expected a V0.5.2 skill checkpoint")
    net = head(method).to(device)
    for k, m in (("head", net), ("actor", ctrl.actor), ("action_encoder", ctrl.action_encoder)):
        m.load_state_dict(d[k], strict=True)
        m.eval().requires_grad_(False)
    return net, method


def simulation(cache):
    """Use the cache split without reassigning rows. Reject repeated source frames."""
    out = {}
    for split in ("train", "val"):
        with np.load(Path(cache)/(split+".npz"), allow_pickle=False) as npz:
            data = {k: npz[k] for k in FIELDS + ("seed", "retry", "stage")}
            n = len(data["seed"])
            if not n:
                raise ValueError("Empty simulation partition")
            if "source" in npz and "frame" in npz:
                keys = set(zip(data["seed"].tolist(), npz["source"].tolist(), npz["frame"].tolist()))
                if len(keys) != n:
                    raise ValueError("Duplicate simulation source frames")
        for k, shape in zip(FIELDS, SHAPES):
            if data[k].shape != (n, *shape) or not np.isfinite(data[k]).all():
                raise ValueError(f"Bad {split} {k}")
        if (any(data[k].shape != (n,) for k in ("seed", "retry", "stage"))
                or not np.issubdtype(data["seed"].dtype, np.integer)
                or not np.isin(data["retry"], [0, 1]).all()
                or not np.isin(data["stage"], np.arange(len(SKILLS))).all()):
            raise ValueError("Invalid training partition fields")
        out[split] = data
    if set(out["train"]["seed"]) & set(out["val"]["seed"]):
        raise ValueError("Simulator layout leakage")
    return out


def verify_cache(cache, sim, old):
    meta = json.loads((Path(cache)/"metadata.json").read_text())
    if any(meta[k] != old[k] for k in ("norm_sha256", "weights_sha256")):
        raise ValueError("Simulation normalization or encoder mismatches the real reference")
    for split, rows in sim.items():
        file = split+".npz"
        if sha(Path(cache)/file) != meta["files"][file]:
            raise ValueError("Cache digest mismatch")
        if any(meta["split"].get(str(s)) != split for s in np.unique(rows["seed"])):
            raise ValueError("Simulation layout mismatch")
        if (not (rows["x"][:, 138:146].argmax(1) == rows["stage"]).all()
                or not (rows["x"][:, 116:119].sum(1) == 1).all()
                or not (rows["x"][:, 119:121].sum(1) == 1).all()):
            raise ValueError("Bad simulated task binding")


def _weights(layouts, stage):
    """Equal total mass by skill, then by root layout within that skill."""
    _, group, freq = np.unique(np.column_stack([stage, layouts]), axis=0,
                               return_inverse=True, return_counts=True)
    group = group.ravel()
    w = 1. / freq[group]
    for j in np.unique(stage):
        mask = stage == j
        w[mask] /= w[mask].sum()
    return w / w.sum()


def plan(seed, nreal, sim, steps, batch=256):
    """Half real, half sim. Reserve up to 1/4 of sim slots for corrections."""
    if steps < 1 or nreal < 1 or batch < 8 or batch % 8:
        raise ValueError("Invalid training size")
    rng = np.random.default_rng(seed)
    retry = sim["retry"].astype(bool)
    if not len(retry):
        raise ValueError("No simulation rows")
    # Avoid overweighting a single rare correction. At most 3x its raw share.
    half = batch // 2
    k = 0 if not retry.any() else (half if retry.all() else max(1, min(half//4, round(3*half*retry.mean()))))
    draws = [rng.integers(nreal, size=(steps, half))]
    for mask, count in ((~retry, half-k), (retry, k)):
        if count:
            p = _weights(sim["seed"][mask], sim["stage"][mask])
            draws.append(nreal + rng.choice(np.flatnonzero(mask), size=(steps, count), p=p))
    return np.column_stack(draws).astype(np.int64), k


def prepare_real(model, source, split, run):
    import torch
    from fit04 import Signals
    from skillfit50 import prepare
    from train import latents
    data = Signals(split, source)
    pak = prepare(data, run, split)
    pak["z"] = latents(model, data)[data.ids]
    pak["x"] = torch.from_numpy(pak["x"]).cuda()
    info = dict(seed=pak["w"]["episode"], stage=pak["w"]["skill"])
    return tuple(pak[k].float() for k in FIELDS), info


def _modules(model, net):
    return dict(head=net, actor=model.control.actor, action_encoder=model.control.action_encoder)


def configure(model, net, group, fused=True):
    import torch
    # Explicitly reset all gradients before reusing the same controller.
    for m in (model, net):
        m.eval().requires_grad_(False)
        m.zero_grad(set_to_none=True)
    modules = _modules(model, net)
    params = []
    for k in UNFREEZE[group]:
        # The last 70 actor rows have zero loss gradient under direct(). Set
        # weight decay to zero for this module so AdamW cannot alter those rows.
        modules[k].train().requires_grad_(True)
        params.append(dict(params=list(modules[k].parameters()), lr=RATES[k],
                           weight_decay=0. if k == "actor" else .001))
    return torch.optim.AdamW(params, fused=fused) if params else None


def check_freeze(model, net, baseline, head_init, group):
    import torch
    blocks = dict(head=(net.state_dict(), head_init))
    current = model.state_dict()
    for name in ("actor", "action_encoder"):
        prefix = "control."+name+"."
        keys = [k for k in baseline if k.startswith(prefix)]
        blocks[name] = ({k: current[k] for k in keys}, {k: baseline[k] for k in keys})
    moved = {k: float(max((a[key]-b[key]).abs().max() for key in b))
             for k, (a, b) in blocks.items()}
    for k, delta in moved.items():
        if not np.isfinite(delta) or ((k in UNFREEZE[group]) != (delta > 0)):
            raise RuntimeError(f"Incorrect parameter update for {k}: {delta}")
    for k in baseline:
        if not k.startswith(("control.actor.", "control.action_encoder.")):
            if not torch.equal(current[k], baseline[k]):
                raise RuntimeError("Unexpected update to "+k)
    for suffix in ("weight", "bias"):
        k = "control.actor.4."+suffix
        if not torch.equal(current[k][70:], baseline[k][70:]):
            raise RuntimeError("Variance rows changed")
    return moved


def swap_red_green(x):
    """Counterfactual binding only. No change to measured evidence or arm."""
    out = x.copy()
    rgb = x[:, 116:119]
    keep = ((rgb[:, 0] + rgb[:, 2]) == 1) & (x[:, 138] == 1) & (x[:, 137] == 1)
    slots = x[:, :18].reshape(len(x), 3, 2, 3)
    keep &= (slots[:, [0, 2], 0, 2] >= .45).all(1)
    new = 2 - rgb[keep].argmax(1)
    out[keep, 116:119] = rgb[keep, ::-1]
    target = slots[keep, new]
    out[keep, 125:131] = target.reshape(len(new), 6)
    b, p = target[:, 0], target[:, 1]
    out[keep, 131:133] = (p[:, :2] - b[:, :2]) * (p[:, 2:] * b[:, 2:])
    return out, keep


def evaluate(net, method, ctrl, arrays, info, std, deploy=False):
    import torch
    from train import amp
    from policy import errors
    z, anchor, prev, x, y = arrays
    net.eval()
    ctrl.eval()
    precision = nullcontext if deploy else amp
    with torch.no_grad(), precision():
        pred = torch.cat([predict(net, method, ctrl, *b).float()
                          for b in zip(*(v.split(512) for v in arrays[:4]))])
    if not torch.isfinite(pred).all():
        raise RuntimeError("Nonfinite predictions")
    metrics = errors(pred, y, std)
    err = (pred-y).abs().mean((1, 2)).cpu().numpy()
    per_group = [float(err[info["seed"] == g].mean()) for g in np.unique(info["seed"])]
    metrics["macro_mae"] = float(np.mean(per_group))
    # The same coordinate map is used for metrics and skillfit50 training.
    # These are model-coordinate errors, not executed robot positions.
    physical = ((pred-y)*std).view(-1, 5, 2, 7)
    arm = x[:, 119:121]
    known = arm.sum(1) == 1
    active = physical[torch.arange(len(pred), device=pred.device), :, arm.argmax(1)]
    # Repeat in the very same batch shape so mixed precision differences do
    # not inflate the estimated dependence on the task condition.
    rebound, keep = swap_red_green(x.cpu().numpy())
    metrics["red_green"] = dict(approach_windows=int(keep.sum()))
    if keep.any():
        changed = torch.as_tensor(rebound, device=pred.device)
        with torch.no_grad(), precision():
            swapped = torch.cat([predict(net, method, ctrl, *b).float() for b in
                                 zip(*(v.split(512) for v in (z, anchor, prev, changed)))])
        delta = ((swapped-pred)*std).view(-1, 5, 2, 7)
        delta = delta[torch.arange(len(pred), device=pred.device), :, arm.argmax(1)]
        sel = torch.as_tensor(keep, device=pred.device)
        metrics["red_green"].update(
            active_xyz5_change_mm=float(delta[sel, -1, :3].norm(dim=1).mean()*1000),
            original_mae=float((pred[sel]-y[sel]).abs().mean()),
            swapped_vs_original_mae=float((swapped[sel]-y[sel]).abs().mean()))
    masks = {k: info["stage"] == j for j, k in enumerate(SKILLS)}
    masks["pick"] = np.isin(info["stage"], [0, 1, 2])
    if "retry" in info:
        masks["retry"] = info["retry"] == 1
    metrics["by_stage"] = {}
    for k, mask in masks.items():
        if not mask.any():
            continue
        sub = dict(n=int(mask.sum()), norm_mae=float(err[mask].mean()))
        idx = torch.as_tensor(mask, device=pred.device) & known
        if idx.any():
            a = active[idx]
            sub.update(active_rows=int(idx.sum()), active_xyz5_mm=float(a[:, -1, :3].norm(dim=1).mean()*1000),
                       active_jaw_mae=float(a[:, :, 6].abs().mean()))
        metrics["by_stage"][k] = sub
    return metrics, per_group


def paired(values):
    """Average the three matched training seeds before resampling held-out roots."""
    result = {}
    for domain in ("sim", "real"):
        av = {}
        for group in UNFREEZE:
            a = [v[domain] for v in values.values() if v["group"] == group]
            if a:
                av[group] = np.mean(a, 0)
        pairs = (("T1", "T0"), ("T2", "T0"), ("T3", "T1"), ("T4", "T3"),
                 ("T3", "BC"), ("BC", "BC0"))
        rows = {}
        for a, b in pairs:
            if a not in av or b not in av:
                continue
            d = av[a]-av[b]
            boot = np.random.default_rng(5201).integers(len(d), size=(10000, len(d)))
            rows[a+"-"+b] = dict(mean=float(d.mean()), lower=int((d < 0).sum()), n=len(d),
                                 ci95=np.percentile(d[boot].mean(1), [2.5, 97.5]).tolist())
        result[domain] = rows
    return result


def fit(group, sd, model, baseline, init, train, ids, validation, std, weights):
    import torch
    from torch.nn import functional as F
    from train import amp, seed
    seed(sd)
    name = f"{group}_{sd}"
    method = "bc" if group.startswith("BC") else "intact"
    net = head(method).cuda()
    net.load_state_dict(init[method], strict=True)
    model.load_state_dict(baseline, strict=True)
    opt = configure(model, net, group)
    modules = _modules(model, net)
    report = dict(group=group, seed=sd, trainable={k: sum(p.numel() for p in m.parameters() if p.requires_grad)
                  for k, m in modules.items()}, trace=[], steps=0)
    if opt:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(ids))
        params = [p for pg in opt.param_groups for p in pg["params"]]
        running = torch.zeros((), device="cuda")
        count = 0
        for step, idx in enumerate(ids, 1):
            opt.zero_grad(set_to_none=True)
            with amp():
                z, anchor, prev, x, y = [v[idx] for v in train]
                pred = predict(net, method, model.control, z, anchor, prev, x)
                loss = F.smooth_l1_loss(pred.float(), y)
            loss.backward()
            running += loss.detach()
            count += 1
            if step == 1 or step % 100 == 0 or step == len(ids):
                grads = {}
                for key, m in modules.items():
                    norms = [p.grad.detach().float().norm() for p in m.parameters() if p.grad is not None]
                    grads[key] = float(torch.stack(norms).norm()) if norms else 0.
                    if key in UNFREEZE[group] and not (grads[key] > 0):
                        raise RuntimeError("Missing gradient for "+key)
                report["trace"].append(dict(step=step, loss=float(running/count), grad_norm=grads))
                running.zero_()
                count = 0
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
        report["steps"] = len(ids)
    report["max_weight_delta"] = check_freeze(model, net, baseline, init[method], group)
    report["variance_rows_frozen"] = report["other_modules_frozen"] = True
    values = dict(group=group)
    for key, (arrays, info) in validation.items():
        report[key], values[key] = evaluate(net, method, model.control, arrays, info, std)
    # Additional read-only diagnostics under the precision used by worker51.
    # Leave the original bf16 comparison intact, including training order.
    report["deployment_precision"] = {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for key, (arrays, info) in validation.items():
            metrics, roots = evaluate(net, method, model.control, arrays, info, std, deploy=True)
            report["deployment_precision"][key] = dict(metrics=metrics, per_root=roots)
    payload = {k: m.state_dict() for k, m in modules.items()}
    payload.update(version="0.5.2", method=method, group=group, seed=sd)
    path = weights/(name+".pt")
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)
    report["sha256"] = sha(path)
    restored, how = load52(model.control, path)
    if how != method or any(not torch.equal(t, restored.state_dict()[k]) for k, t in net.state_dict().items()):
        raise ValueError("Checkpoint read-back failed")
    print(name, "sim", report["sim"]["macro_mae"], "real", report["real"]["macro_mae"],
          "delta", report["max_weight_delta"], flush=True)
    return report, values


def main():
    import torch
    from audit import ROOT, OUT, load, save
    from extract04 import SPLIT_HASH, partitions
    from features import CACHE
    from fit04 import BASE
    from policy import Agent, restore
    from train import seed
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="v052_fit")
    p.add_argument("--cache", type=Path, default=Path("cache/v052_sim"))
    p.add_argument("--steps", type=int, default=640)
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    if not args.run.replace("_", "").isalnum() or not args.run.startswith("v052_"):
        p.error("Expected fresh v052_ run ID")
    seed()
    split = partitions()
    source = ROOT/"runs/extract04_20261226_214940"
    old = load(ROOT/"runs/v050_skill/skillfit.json")
    norm = load(OUT/"norm.json")
    if (len(split["train"]) != 361 or len(split["val"]) != 45
            or norm != load(BASE/"input.json")["norm"]
            or sha(OUT/"norm.json") != old["norm_sha256"]
            or sha(BASE/"intact/best.pt") != old["weights_sha256"]
            or load(source/"index04.json")["split_sha256"] != SPLIT_HASH
            or load(CACHE/"config.json")["split_hash"] != SPLIT_HASH
            or old["split_sha256"] != SPLIT_HASH):
        raise ValueError("Unexpected frozen data or reference model")
    sim = simulation(args.cache)
    verify_cache(args.cache, sim, old)
    run = ROOT/"runs"/args.run
    weights = ROOT/"weights"/args.run
    if run.exists() or weights.exists():
        raise FileExistsError("Choose a new experiment ID")
    run.mkdir()
    weights.mkdir()
    paths = {m: ROOT/"weights/v050_skill"/("skill_"+m+".pt") for m in ("bc", "intact")}
    config = dict(version="0.5.2", task="offline paired actor fine-tuning", seeds=SEEDS,
                  groups=UNFREEZE, steps=args.steps, batch=args.batch, initial_lr=RATES,
                  objective="SmoothL1 5x14 normalized, AdamW cosine, fixed final step, same batches by seed",
                  sampler="50% uniform real windows, 50% simulation by retry stratum, then skill, then layout",
                  seed_for_simulation=601, reference_heads={k: sha(v) for k, v in paths.items()},
                  norm_sha256=old["norm_sha256"], split_sha256=SPLIT_HASH,
                  encoder_actor_sha256=old["weights_sha256"], code_sha256=sha(__file__),
                  cache=str(args.cache), cache_metadata_sha256=sha(args.cache/"metadata.json"),
                  simulation={}, draws={}, real={})
    for k, d in sim.items():
        config["simulation"][k] = dict(layouts=np.unique(d["seed"]).tolist(), n=len(d["seed"]),
            retry=int(d["retry"].sum()), by_stage={s:int((d["stage"] == i).sum()) for i, s in enumerate(SKILLS)},
            sha256=sha(args.cache/(k+".npz")))
    model = restore(Agent, BASE/"intact").eval().requires_grad_(False)
    baseline = {k: v.detach().clone() for k, v in model.state_dict().items()}
    init = {k: torch.load(path, weights_only=True, map_location="cuda") for k, path in paths.items()}
    train = None
    validations = {}
    for k in ("train", "val"):
        real, info = prepare_real(model, source, k, run)
        n = len(real[0])
        if n != old["coverage"][k]["windows"] or not np.array_equal(np.unique(info["seed"]), sorted(split[k])):
            raise ValueError("Inconsistent real windows")
        simt = tuple(torch.as_tensor(sim[k][f], dtype=torch.float32, device="cuda") for f in FIELDS)
        config["real"][k] = dict(n=n, episodes=np.unique(info["seed"]).tolist())
        if k == "train":
            train = tuple(torch.cat((u, v), dim=0) for u, v in zip(real, simt))
        else:
            validations = dict(real=(real, info), sim=(simt, sim[k]))
        print("Data", k, "real", n, "simulation", len(simt[0]), flush=True)
    std = torch.tensor(norm["action"]["std"], device="cuda", dtype=torch.float32)
    result, grouped = {}, {}
    for sd in SEEDS:
        draws, corrections = plan(sd, config["real"]["train"]["n"], sim["train"], args.steps, args.batch)
        config["draws"][sd] = dict(sha256=hashlib.sha256(draws.tobytes()).hexdigest(),
                                   corrections_per_batch=corrections)
        save(run/"config.json", config)
        ids = torch.from_numpy(draws).cuda()
        for group, trainable in UNFREEZE.items():
            if not trainable and sd != SEEDS[0]:
                continue
            key = f"{group}_{sd}"
            result[key], grouped[key] = fit(group, sd, model, baseline, init, train,
                                            ids, validations, std, weights)
            save(run/(key+".json"), result[key])
    deployed = {k: dict(group=v["group"], **{d:r["per_root"] for d,r in v["deployment_precision"].items()})
                for k, v in result.items()}
    report = dict(config=config, metrics=result, per_root=grouped, paired_macro=paired(grouped),
                  paired_macro_deployment_precision=paired(deployed),
                  caveat="Offline normalized MAE. Mean across training seeds then paired by validation layout or episode. No simulator rollouts.")
    save(run/"summary.json", report)
    print("TRAIN52_OK", json.dumps(report["paired_macro"]), flush=True)


if __name__ == "__main__":
    main()
