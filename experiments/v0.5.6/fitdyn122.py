"""Train the fixed VII+1 spatial actor factorial. No checkpoint selection."""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

import dyn116
import dyn122 as d
import fit92
import train97
from dyn122 import GROUPS, FIT, SEEDS, ALPHA, ds, key
from protocol121 import ROOT, PREV, load, digest, artifact, config, contract, bounded, run_many

OUT = ROOT / "runs" / FIT
WEIGHTS = ROOT / "weights" / FIT
STEPS = 1200
BATCH = 16
KEYS = [(g, s) for s in SEEDS for g in GROUPS]
UPDATES = len(KEYS) * STEPS
TESTS = ("test_dyn122", "test_dyn116", "test_robotdata91")


def design():
    files = ds.inputs91() + ["src/" + f + ".py" for f in TESTS]
    cap = config()["allocation"][FIT]
    assert cap == 3600 and len(KEYS) == 10
    return contract(FIT, files,
        dict(unit={}, pilot={}, fit=dict(gpu_seconds=cap, updates=UPDATES), evaluate={}, verify={}),
        "Do action-conditioned forward and visual inverse losses improve a common spatial Actor?",
        criterion="All 10 final weights only. Paired initializations, samples and noise. "
                  "Recompute dev actions twice after CPU reload. Keep zero/negative sensitivity and scores.",
        hypothesis="Conditioning one shared spatial gain predictor on the task and intent may reduce "
                   "underreach on either arm. The dynamics branches can help or hurt at matched update count.",
        training=[key(g,s) for g,s in KEYS], seeds=list(SEEDS), steps=STEPS, batch=BATCH,
        groups=list(GROUPS), alpha=ALPHA,
        sample="34 accepted ordinary training trajectories. Ten development demonstrations only for evaluation. "
               "Uniform trajectories and valid 8-boundary starts with replacement, mask missing +3 goals.",
        loss="All groups regress deployed 5x14 plus .15 local origin jitter. I00 adds .05 detached +3 target "
             "and .02 SIGReg. I10 adds .1 Forward, I01 .1 visual inverse, I11 adds both to I00.",
        optimizer="AdamW .0005 cosine to .00005, wd .001, clip 1. All update counts equal, FLOPs can differ.",
        audit="Fixed-state zero/swapped intent, +20 mm block X shift through latent-only and complete path, "
              "zero coefficient baseline. FLOPs count linear multiply-adds only, two per MAC.")


def draws(s):
    # Uniform in the same 34 trajectories and 107 legal starts as VII.
    gen = np.random.default_rng(s + 9241)
    ix = np.stack((gen.integers(34, size=(STEPS, BATCH)), gen.integers(107, size=(STEPS, BATCH))), -1)
    noise = torch.randn((STEPS, BATCH, 7, 2, 7), generator=torch.Generator().manual_seed(12200 + s))
    noise *= torch.tensor([.006, .006, .006, .025, .025, .025, .025])
    return ix, noise


def signature(ix, noise):
    return dict(draw=hashlib.sha256(ix.tobytes()).hexdigest(),
                noise=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
                valid=int(np.minimum(7, 111 - ix[..., 1]).sum()))


def prepare():
    (a, b, _), beta = train97.check_data()
    assert tuple(a["y"].shape) == (34,114,5,14)
    assert tuple(b["y"].shape) == (10,114,5,14)
    origin = d.hand_pose(a).flatten(-2).unsqueeze(-2)
    ref = .5 * (a["ref"] + origin)
    stats = ds._moments(a["y"], ref)
    torch.testing.assert_close(ref + ds.decode91(ds.normalize91(a["y"] - ref, stats), stats),
                               a["y"], rtol=0., atol=2.e-6)
    return a, b, beta, stats


def linear_flops(model, fn):
    """A reproducible lower bound. Excludes attention products, BN and activation costs."""
    macs = []
    def record(layer, inputs, output):
        macs.append(output.numel() * layer.in_features)
    handles = [m.register_forward_hook(record) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    try:
        with torch.no_grad():
            fn()
    finally:
        for h in handles:
            h.remove()
    return 2 * sum(macs)


def pilot():
    a, _, beta, stats = prepare()
    s = SEEDS[0]
    ix, noise = draws(s)
    seq = d.sequence(a, ix[0])
    x = {k:seq[k][:,0] for k in ds.INPUT}
    probes = {}
    for g in GROUPS:
        m = d.create(g, s, beta, stats).eval()
        target = m.target(m.state(x), x).detach().requires_grad_()
        y = m.predict_packet(x, goal=target)[0]
        change = float(torch.autograd.grad(y.square().sum(), target)[0].abs().sum())
        assert math.isfinite(change) and change > 0.
        p = dyn116.pilot(m, seq)
        probes[g] = dict(init=fit92.sha(m), goal_input_l1=change,
                         linear_flops_per_batch=linear_flops(m, lambda: m.objective(seq, noise[0])),
                         linear_flops_per_packet=linear_flops(m, lambda: m.predict_packet(x)) // len(y),
                         **p)
    assert len({v["init"] for v in probes.values()}) == 1
    return dict(probes=probes, meta=artifact(PREV,"pilot")["meta"],
                stats={str(ALPHA):{k:stats[k].tolist() for k in ("mean","std")}},
                draws={str(s):signature(*draws(s)) for s in SEEDS})


def train(rank):
    assert os.environ["HJ_RUN_ID"] == FIT and os.environ["HJ_TASK_ID"] == "fit"
    assert rank in (0,1,2) and os.environ["CUDA_VISIBLE_DEVICES"] == str(rank)
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    a, _, beta, stats = prepare()
    data = {k:a[k].cuda() for k in (*ds.INPUT,"y")}
    for g,s in KEYS[rank::3]:
        m = d.create(g,s,beta,stats).cuda()
        ix, noise = draws(s)
        k = key(g,s)
        rec = dict(source=FIT, name=g, seed=s, gpu=rank, alpha=ALPHA, logs=[],
                   actor=fit92.sha(m.core.intent_actor), init=fit92.sha(m),
                   params=sum(p.numel() for p in m.parameters()),
                   learned=sum(p.numel() for p in m.parameters() if p.requires_grad),
                   **signature(ix, noise))
        jitter = noise.cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=.0005, weight_decay=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00005)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        count = 0
        for i, rows in enumerate(ix):
            torch.manual_seed(s * 10000 + i + 1)
            opt.zero_grad(set_to_none=True)
            seq = d.sequence(data, rows)
            count += int(seq["valid_goal"].sum())
            loss, terms = m.objective(seq, jitter[i])
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
            if i + 1 in (1, STEPS//2, STEPS):
                rec["logs"].append(dict(step=i+1, grad=float(grad), loss=loss.item(),
                    gradients=train97.gradients(m), terms={k:v.item() for k,v in terms.items()}))
            opt.step()
            scheduler.step()
        torch.cuda.synchronize()
        assert count == rec["valid"]
        rec.update(seconds=time.perf_counter()-start, peak_mb=torch.cuda.max_memory_allocated()/1.e6,
                   actor_after=fit92.sha(m.core.intent_actor), after=fit92.sha(m))
        assert rec["init"] != rec["after"] and rec["actor"] != rec["actor_after"]
        path = WEIGHTS / (k+".pt")
        with path.open("xb") as f:
            torch.save(dict(name=g, seed=s, alpha=ALPHA, beta=beta, stats=stats,
                            version=d.VERSION, model=m.state_dict()), f)
        rec["sha"] = digest(path)
        with (OUT / (k+".json")).open("x") as f:
            json.dump(rec, f, allow_nan=False)
        print("trained", k, round(rec["seconds"],2), flush=True)
        del m, opt, scheduler, jitter, seq, loss, terms


def fitted():
    records = {}
    for s in SEEDS:
        expected = signature(*draws(s))
        for g in GROUPS:
            k = key(g,s)
            v = load(OUT / (k+".json"))
            assert (v["source"],v["name"],v["seed"],v["alpha"]) == (FIT,g,s,ALPHA)
            assert v["gpu"] == KEYS.index((g,s)) % 3
            assert digest(WEIGHTS / (k+".pt")) == v["sha"]
            assert all(v[n] == value for n,value in expected.items())
            assert [j["step"] for j in v["logs"]] == [1,600,1200]
            records[k] = v
        for name in ("init","actor","draw","noise","valid","params"):
            assert len({records[key(g,s)][name] for g in GROUPS}) == 1
    assert len({v["sha"] for v in records.values()}) == len(KEYS)
    return records


@torch.inference_mode()
def intervention(m, x, y, ref):
    """Do not change any scoring sample. Replay all ten held-out tapes once per intervention."""
    def difference(other):
        err = (other-y).reshape(-1,5,2,7)
        mm = 1000. * err[...,:3].norm(dim=-1)
        return dict(mm=mm.mean().item(), fifth=mm[:,-1].mean().item(),
                    jaw=err[...,6].abs().mean().item(),
                    each_hand=mm.mean((0,1)).tolist())

    z = m.state(x)
    goal = m.target(z,x)
    torch.testing.assert_close(y, m.predict_packet(x, goal=goal)[0], rtol=0., atol=1.e-6)
    changed = dict(x, goals=x["goals"].clone())
    changed["goals"][...,0] += .020 * (x["ids"]>0)
    swapped = goal.reshape(10,114,-1).roll(1,0).flatten(0,1)
    shifted = m.target(z,changed)
    # A same-state intervention on the latent holds the spatial basis and
    # reference fixed. The complete intervention deliberately changes both.
    result = dict(actor_off=difference(ref), zero_intent=difference(m.predict_packet(x, goal=z)[0]),
                  permute_goal=difference(m.predict_packet(x, goal=swapped)[0]),
                  shift_latent=difference(m.predict_packet(x,goal=shifted)[0]),
                  shift_full=difference(m.predict_packet(changed)[0]))
    return result


@torch.inference_mode()
def evaluate(m,b):
    x = {k:b[k].flatten(0,1) for k in ds.INPUT}
    y, ref, mu = m.predict_packet(x)
    assert torch.isfinite(y).all() and mu.shape == (1140,70)
    torch.testing.assert_close(y, ref+mu.reshape_as(y)*m.norm_std+m.norm_mean, atol=1.e-6, rtol=0.)
    expected = .5 * (b["ref"].flatten(0,1) + d.hand_pose(x).flatten(-2).unsqueeze(-2))
    torch.testing.assert_close(ref, expected, atol=1.e-6, rtol=0.)
    err = (y-b["y"].flatten(0,1)).reshape(10,114,5,2,7)
    pos = err[...,:3].norm(dim=-1)*1000.
    jaw = b["y"].reshape(10,114,5,2,7)[...,6]
    last = x["prev"][:,-1].reshape(10,114,2,7)[...,6]
    pre = torch.cat((last[:,:,None],jaw[:,:,:-1]),2)
    closing = jaw-pre>.03
    sustain = torch.minimum(jaw,pre)>.7
    assert closing.any() and sustain.any()
    return dict(mm=pos.mean().item(), last=pos[:,:,4].mean().item(),
                jaw=err[...,6].abs().mean().item(), by_root=pos.mean((1,2,3)).tolist(),
                n_close=int(closing.sum()), n_hold=int(sustain.sum()),
                close_z_mm=err[...,2][closing].abs().mean().item()*1000.,
                hold_mm=pos[sustain].mean().item(), per_hand=pos.mean((0,1,2)).tolist(),
                intervention=intervention(m,x,y,ref))


def offline():
    a,b,beta,stats = prepare()
    records = fitted()
    rows = {}
    for g,s in KEYS:
        k = key(g,s)
        m = d.restore(WEIGHTS / (k+".pt"), expected=(g,s))
        assert m.eval() is m and fit92.sha(m)==records[k]["after"]
        torch.testing.assert_close(m.beta, beta)
        for field,value in stats.items():
            torch.testing.assert_close(getattr(m,"norm_"+field), value)
        seq = d.sequence(a, draws(s)[0][0])
        # Rerun the single-loss gradient checks on trained parameters. Never
        # select a checkpoint based on intervention magnitude or offline score.
        probe = dyn116.pilot(m,seq)
        rows[k] = dict(**evaluate(m,b), branch_gradients=probe["branches"], inverse=probe["inverse"])
    return rows


def execute(stage, plan):
    assert plan["run_id"] == FIT and plan["budget"]["updates"] == UPDATES
    torch.set_num_threads(2)
    if stage == "unit":
        run_many([[sys.executable, "-B", "-m", "unittest", *TESTS]], False)
        return dict(tests=True)
    if stage == "pilot":
        return pilot()
    if stage == "fit":
        OUT.mkdir()
        WEIGHTS.mkdir()
        bounded([[sys.executable,"-B","-u","src/fitdyn122.py",str(i)] for i in range(3)])
        return fitted()
    assert stage in ("evaluate","verify")
    rows = offline()
    f = OUT / "offline.json"
    if stage == "verify":
        assert load(f) == rows
    else:
        with f.open("x") as stream:
            json.dump(rows,stream,allow_nan=False)
    return rows


if __name__ == "__main__":
    train(int(sys.argv[1]))
