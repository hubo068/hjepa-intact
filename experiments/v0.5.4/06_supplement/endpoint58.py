"""Independent five-step endpoint predictor for the V0.5.4 supplement.

Run at project root after selecting a single A10 in CUDA_VISIBLE_DEVICES
and sourcing src/env.sh. Train on cached train rows; validate only step five.
The checkpoint uses net54's BC format for compatibility. Never deploy the
four unsupervised rows or the unused target-revision module as predictions.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation

import train54 as prior
from net54 import Model, restore, sha, world
from space53 import tools

SEED = 601
INITIAL = Path("weights/v052p/BC_601.pt")
DEST = Path("weights/v054b/End_601.pt")
SUMMARY = Path("runs/v054b_endpoint/summary.json")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def endpoint(net, *x):
    """Return only the normalized step-five [batch,7] prediction, no Actor."""
    require(net.core.bc, "only the independent BC decoder is allowed")
    return net(None, *x)[0][:, -1, :]


def world_endpoint(d, raw):
    """Decode a single right-arm endpoint with the worker55 common calibration."""
    raw = np.asarray(raw)
    require(raw.shape == (len(d["state"]), 7), "expected one endpoint per item")
    return world(d, raw[:, None, :], None)[0][:, 0, :]


@torch.no_grad()
def predict(net, x):
    net.eval()
    raw = torch.cat([endpoint(net, *chunk) for chunk in zip(*(v.split(256) for v in x))])
    require(torch.isfinite(raw).all().item(), "non-finite endpoint")
    return raw.cpu().numpy()


def metrics(d, raw):
    cmd = world_endpoint(d, raw)
    actual = tools(cmd)
    wanted = tools(d["y"][:, -1, 7:])
    current = tools(d["state"][:, 7:])
    mm = np.linalg.norm(actual[:, :3] - wanted[:, :3], axis=1) * 1000
    angles = np.rad2deg((Rotation.from_rotvec(actual[:, 3:6]) *
                         Rotation.from_rotvec(wanted[:, 3:6]).inv()).magnitude())
    jaw = np.abs(cmd[:, 6] - d["y"][:, -1, 13])
    u, a = d["u"], d["A"]
    hold = u >= a+11
    strata = dict(all=u>=0, approach=u<a, down=(u>=a)&(u<a+4), close=(u>=a+4)&(u<a+7),
                  lift=(u>=a+7)&~hold, hold=hold, long=a==10, short=a==7,
                  shifted=np.linalg.norm(d["target"]-d["base"],axis=1)>.015,
                  first=d["retry"]==0, retry=d["retry"]==1, red=d["color"]==0,
                  green=d["color"]==2, green_hold=hold&(d["color"]==2))
    stats = {}
    for k, sel in strata.items():
        if not sel.any():
            continue
        stats[k] = dict(windows=int(sel.sum()), layouts=int(np.unique(d["seed"][sel]).size),
                        tcp_mm=float(mm[sel].mean()), tcp95=float(np.percentile(mm[sel],95)),
                        angle_deg=float(angles[sel].mean()), jaw_mae=float(jaw[sel].mean()))
        if k in ("hold","green_hold"):
            stats[k].update(dz_from_measured_mm=float(1000*(actual[sel,2]-current[sel,2]).mean()),
                            dz_error_mm=float(1000*(actual[sel,2]-wanted[sel,2]).mean()),
                            open_fraction=float((cmd[sel,6]>2.5).mean()))
    return stats


def data():
    old = prior.read("runs/v053_fit/summary.json")["config"]
    meta = prior.read(prior.DATA/"metadata.json")
    require(prior.STEPS == old["steps"] == 1100 and prior.BATCH == old["batch"] == 128,
            "reference training schedule changed")
    for name, digest in old["code"].items():
        require(sha(Path("src")/name) == digest, f"reference source changed: {name}")
    require(old["cache"] == sha(prior.DATA/"metadata.json"), "training manifest changed")
    require(old["norm"] == meta["norm_sha256"] == sha(prior.OUT/"norm.json"), "norm mismatch")
    require(old["encoder"] == meta["weights_sha256"] == sha(prior.BASE/"intact/best.pt"), "encoder mismatch")
    require(old["plan"] == meta["plan_sha256"] == sha(meta["plan"]), "split manifest mismatch")
    require(old["initial"]["BC"] == sha(INITIAL), "initial BC mismatch")
    tr, va = (prior.dataset(part,meta) for part in ("train","val"))
    d = tr[0]
    require(set(d["seed"]).isdisjoint(va[0]["seed"]), "overlapping train/val layouts")
    # Same A/retry strata, layout partition and exact draw order as train54.
    _, inv, counts = np.unique(np.column_stack((d["A"],d["retry"])), axis=0,
                               return_inverse=True,return_counts=True)
    p = 1./np.sqrt(counts[inv.ravel()])
    draws = np.random.default_rng(SEED).choice(len(p), size=(prior.STEPS,prior.BATCH), p=p/p.sum())
    fingerprint = hashlib.sha256(draws.tobytes()).hexdigest()
    require(fingerprint == old["draws"][str(SEED)], "reference draw order changed")
    config = dict(seed=SEED, steps=prior.STEPS, batch=prior.BATCH, draws_sha256=fingerprint,
                  initial=str(INITIAL), initial_sha256=old["initial"]["BC"], reference_code=old["code"],
                  source_sha256=sha(Path(__file__)), cache_sha256=old["cache"], norm_sha256=old["norm"],
                  plan_sha256=old["plan"], feature_encoder_sha256=old["encoder"],
                  training="BC head, right arm step 5 only, no Actor or target revision loss",
                  inference="Read only [:,-1,:], world(d, endpoint[:,None,:], None). No calibration.",
                  validation="Step 5 only, before interpolation, feedback or safety projection.",
                  groups={part:dict(windows=len(split[0]["seed"]),
                                   layouts=len(np.unique(split[0]["seed"])),
                                   sha256=meta["files"][part+".npz"])
                          for part,split in (("train",tr),("val",va))})
    return tr, va, torch.as_tensor(draws,dtype=torch.long,device="cuda"),config


def fit(net, tr, draws):
    net.train()
    # Stay serialization-compatible with net54, but no revision or Actor loss.
    net.relocalize.requires_grad_(False)
    output = net.core.trunk[-1]
    require(output.out_features == 70, "expected 5 x 14 BC output")
    initial_w, initial_b = output.weight.detach().clone(), output.bias.detach().clone()
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=1.8e-4,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,prior.STEPS,eta_min=1e-6)
    weights = prior.ten([2.,2.5,2.,.5,.5,.5,2.])
    x, target = tr[1], tr[2][:, -1, :]
    trace = []
    for step, b in enumerate(draws, 1):
        optimizer.zero_grad(set_to_none=True)
        pred = endpoint(net, *(v[b] for v in x))
        loss = (F.smooth_l1_loss(pred,target[b],reduction="none",beta=.04)*weights).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if step==1 or step%200==0 or step==prior.STEPS:
            require(torch.count_nonzero(output.weight.grad[:-7]).item() == 0 and
                    torch.count_nonzero(output.bias.grad[:-7]).item() == 0, "unexpected output gradients")
            require(grad.item()>0 and torch.count_nonzero(output.weight.grad[-7:]).item()>0,
                    "supervised endpoint did not receive gradients")
            trace.append(dict(step=step, loss=loss.item(), grad=grad.item(),
                              lr=optimizer.param_groups[0]["lr"]))
            print("STEP",trace[-1],flush=True)
        optimizer.step()
        schedule.step()
        # AdamW would otherwise apply weight decay even to zero-gradient rows.
        with torch.no_grad():
            output.weight[:-7].copy_(initial_w[:-7])
            output.bias[:-7].copy_(initial_b[:-7])
    require(torch.equal(output.weight[:-7],initial_w[:-7]) and
            torch.equal(output.bias[:-7],initial_b[:-7]), "inactive decoder rows changed")
    delta = float((output.weight[-7:].detach()-initial_w[-7:]).abs().max())
    require(delta > 0, "endpoint readout unchanged")
    return trace,delta


def main():
    start_time = time.monotonic()
    require(not DEST.exists() and not SUMMARY.exists(), "refusing to overwrite prior experiment")
    require(not os.environ.get("PYTHONOPTIMIZE") and __debug__, "reference checks require assertions")
    require(torch.cuda.device_count()==1, "select one GPU before training")
    prior.seed(SEED)
    tr, va, draws, cfg = data()
    cfg.update(gpu=torch.cuda.get_device_name(), visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               torch_version=str(torch.__version__))
    start = torch.load(INITIAL,map_location="cpu",weights_only=True)
    require(start["group"]=="BC" and start["seed"]==SEED, "unexpected BC initialization")
    prior.seed(SEED)
    net = Model(bc=True).cuda()
    net.core.load_state_dict(start["net"],strict=True)
    revision = {k:v.detach().clone() for k,v in net.relocalize.state_dict().items()}
    before = metrics(va[0],predict(net,va[1]))
    print("BEFORE",before["all"],cfg["groups"],flush=True)
    trace, delta = fit(net,tr,draws)
    require(all(torch.equal(r,net.relocalize.state_dict()[k]) for k,r in revision.items()),
            "unused revision head changed")
    raw = predict(net,va[1])
    after = metrics(va[0],raw)
    ckpt = dict(group="BC",version="v053",seed=SEED,endpoint_only=True,supervised_step=5,
                net={k:v.detach().cpu() for k,v in net.state_dict().items()},
                actor=start["actor"],encoder=start["encoder"])
    # Freeze and restore the compatibility payload only after optimization.
    # No Actor, action encoder or backbone appears in the fitted model.
    payload = io_bytes(ckpt)
    reloaded = torch.load(payload,map_location="cpu",weights_only=True)
    ctrl = prior.restore(prior.Agent,prior.BASE/"intact").requires_grad_(False).eval().control
    test_net = restore(ctrl,reloaded)
    require(all(torch.equal(value, module.state_dict()[k].cpu())
                for name,module in (("actor",ctrl.actor),("encoder",ctrl.action_encoder))
                for k,value in start[name].items()), "compatibility payload changed")
    check = predict(test_net,va[1])
    np.testing.assert_allclose(check,raw,rtol=1e-6,atol=1e-6)
    readback = float(np.abs(check-raw).max())
    require(all(np.isfinite(m["tcp_mm"]) for m in after.values()), "invalid validation metrics")
    DEST.parent.mkdir(parents=True,exist_ok=True)
    SUMMARY.parent.mkdir(parents=True,exist_ok=True)
    payload.seek(0)
    digest = hashlib.sha256(payload.getbuffer()).hexdigest()
    with DEST.open("xb") as dest:
        dest.write(payload.getbuffer())
    require(sha(DEST)==digest, "saved model checksum mismatch")
    checks = dict(actor_used_in_training=False, actor_and_encoder_unchanged=True,
                  calibration_unchanged=True, unused_decoder_rows_unchanged=True,
                  max_endpoint_weight_change=delta, reload_max_abs=readback, draw_order_matches=True)
    summary = dict(name="End_601",path=str(DEST),sha256=digest,config=cfg,checks=checks,
                   before=before,validation=after,trace=trace,seconds=time.monotonic()-start_time)
    prior.save(SUMMARY,summary)
    print("ENDPOINT58_DONE",digest,after["all"],after["hold"],summary["seconds"],flush=True)


def io_bytes(ckpt):
    import io
    buffer = io.BytesIO()
    torch.save(ckpt,buffer)
    buffer.seek(0)
    return buffer


if __name__ == "__main__":
    main()
