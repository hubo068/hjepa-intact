"""Read-only CPU replay of V0.5.5 supplement 2 on the original A10 host.

No robot, simulator, optimizers, GPU or raw demonstration readers. Historical
auditors are used as frozen scorers. The only write is a new JSON receipt.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ARCHIVE = Path("/data/hubo/H-JEPA+INTACT")
INPUTS = ("robot", "prev", "views", "ids", "skills", "goals")
FINGERPRINTS = {
    "artifacts/v01/split.json": "edeb4fd0b152b7103dc3b5dc5165968192c5953f9da138545db31b71832776e3",
    "logs/v055c_design.json": "ea8df541aace18cc93da8d96d36778d8f7db90b31606cbc9f4102fead2c7f8f6",
    "logs/v055f_design.json": "9fbc32f33bbeccea135c9959a68099ac7c8ab68bd16e0aa529cd16a82109f637",
    "logs/v055f_selection.json": "56e1d43483fb0f3c11bcb4a5be8409e94b22a79ae272763990741951b0303d7f",
    "logs/v055g_fit.json": "d1515dbe8946ba2b82e89c1eb83fb3408f669c03743f9443a2fe9127c11ae6cc",
    "logs/v055g_screen.json": "3163b0097e3597ce9ab654a51ee114321831294de976988ea56281e0ad71c4aa",
    "logs/v055h_timing.json": "7d711c638e8def0b49613d4edf0f480518dbc294badfbcc860cd04268bfc8ee1",
}
METHODS = ("BC", "I00", "Fwd", "Inv", "Split", "Blind", "Clean")
SEEDS = (681, 682, 683, 684)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(path, expected):
    require(path.is_file() and not path.is_symlink(), f"missing or linked input {path}")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    require(actual == expected, f"fingerprint mismatch {path}")
    return actual


def partition(ids, expected):
    require(set(ids) == set(expected), "missing or unexpected partitions")
    seen = set()
    for name, count in expected.items():
        values = ids[name]
        require(len(values) == count and all(type(x) is int for x in values),
                f"wrong count or ID type {name}")
        require(len(set(values)) == count and not seen.intersection(values),
                f"duplicate or shared root in {name}")
        seen.update(values)
    return expected


def frozen(root):
    for path, sha in FINGERPRINTS.items():
        verified(root/path, sha)
    real = read(root/"artifacts/v01/split.json")
    require(real["task"] == "put_blocks_to_color", "unexpected task")
    split = partition(real["partitions"], {"train": 361, "val": 45, "test": 45})
    roots = read(root/"logs/v055c_design.json")["seeds"]
    planned = read(root/"logs/v055f_selection.json")["planned"]
    sim = partition(dict(train=sum([roots[f"train{i:02}"] for i in range(7)], []),
                         dev=roots["dev"], prior=roots["screen0"]+roots["screen1"],
                         fresh=sum(planned, [])), {"train": 70, "dev": 10, "prior": 20, "fresh": 40})
    sources = {}
    for file, key in (("v055f_design", "source"), ("v055g_fit", "source"), ("v055h_timing", "sources")):
        for name, sha in read(root/"logs"/(file+".json"))[key].items():
            sources[name] = verified(root/"src"/name, sha)
    return dict(real=split, sim=sim, blind_contents_read=False), sources


def loss_keys(group):
    require(group in METHODS, "unexpected group")
    keys = {"action", "smooth"}
    if group in ("Fwd", "Split", "Blind", "Clean"):
        keys.add("forward")
    if group in ("Fwd", "Split", "Clean"):
        keys.update(("position", "relative", "hold", "lost"))
    if group in ("Inv", "Split", "Blind", "Clean"):
        keys.update(("next", "far"))
    return keys


def check_log(group, log):
    require([r["step"] for r in log] == [1, *range(100, 901, 100)], "training step budget")
    for row in log:
        require(set(row) == loss_keys(group) | {"step", "loss"}, f"{group} loss mismatch")
        require(all(math.isfinite(x) for x in row.values()), "nonfinite training log")


def check_gradients(group, norms):
    expected = {"actor", "action_encoder", "vision_projection", "fusion", "intent", "phase"}
    losses = loss_keys(group)
    if "forward" in losses:
        expected.add("forward")
    if "next" in losses:
        expected.add("inverse")
    if "hold" in losses:
        expected.add("objects")
    require(all(math.isfinite(x) and x >= 0 for x in norms.values()), "nonfinite gradient")
    require({k for k, v in norms.items() if v > 0} == expected, f"gradient mismatch {group}: {norms}")


def gradient_probe(net, batch):
    """Frozen checkpoint, real first draw, CPU fp32, no optimizer or noise."""
    import torch
    net.train()
    net.zero_grad(set_to_none=True)
    loss, terms = net.objective(batch)
    require(torch.isfinite(loss).item() and set(terms) == loss_keys(net.method), "objective mismatch")
    loss.backward()
    parts = dict(actor=net.bc if net.method == "BC" else net.control.actor,
                 action_encoder=net.control.action_encoder, forward=net.control.layers,
                 inverse=getattr(net, "inverse", None), objects=net.outcome,
                 vision_projection=net.vision, fusion=net.fuse, intent=net.intent,
                 phase=net.phase, progress_estimator=net.stage)
    norms = {k: sum(float(p.grad.detach().abs().sum()) for p in module.parameters()
                    if p.grad is not None) if module is not None else 0. for k, module in parts.items()}
    check_gradients(net.method, norms)
    net.zero_grad(set_to_none=True)
    net.eval()
    # Mutating the withheld labels must leave the actual execution interface unchanged.
    x = {k: batch[k] for k in INPUTS}
    with torch.inference_mode():
        y, _, _, _, ref = net(**x)
        require(y.shape == (192, 5, 14), "wrong action size")
        # Isolate the actor branch. Its removal leaves the mixed reference only.
        handle = parts["actor"].register_forward_hook(lambda m, args, out: torch.zeros_like(out))
        try:
            counterfactual = net(**x)[0]
        finally:
            handle.remove()
        torch.testing.assert_close(counterfactual, ref, atol=0, rtol=0)
        diffs = (y-ref).abs().amax(0)
        require((diffs > 0).all().item(), "missing action channel")
        # Changing all auxiliary training-only inputs cannot affect actor output.
        altered = {k: v if k in INPUTS else torch.full_like(v, float("nan")) for k, v in batch.items()}
        torch.testing.assert_close(net(**{k: altered[k] for k in INPUTS})[0], y, atol=0, rtol=0)
    return dict(grad_l1=norms, active_channels=int((diffs > 0).sum()),
                action_head="bc" if net.method == "BC" else "control.actor",
                loss_keys=sorted(terms), loss=float(loss.detach()))


def training(root, plan):
    import numpy as np
    import torch
    import dataset69 as ds
    import train69 as tr
    from net65 import INPUT
    require(tuple(INPUT) == INPUTS, "unapproved policy input fields")
    require(tr.PROJECT == root and tr.design() == read(tr.PLAN), "training protocol drift")
    verified(tr.OUT/"summary.json", plan["summary"])
    summary = read(tr.OUT/"summary.json")
    keys = {j["key"] for j in plan["jobs"]}
    require(set(summary) == keys and len(keys) == 25, "wrong checkpoint set")
    regular = ds.load(tr.TAGS[:7], False)
    prior = tr.build_prior(regular)
    train = ds.join(regular, ds.load(tr.TAGS[:7], True))
    for changed in (False, True):
        dev = ds.load(["dev"], changed)
        require(set(train["seed"]).isdisjoint(dev["seed"]), "development leakage")
    matrices = ds.tensors(train, device="cpu")
    probes = {}
    for seed in SEEDS:
        draws, signature = ds.indices(train, seed)
        common = set()
        for method in METHODS:
            if method == "Clean" and seed != SEEDS[0]:
                continue
            key = f"{method}_{seed}"
            r = summary[key]
            require(read(tr.OUT/(key+".json")) == r and r["method"] == method
                    and r["seed"] == seed and r["variant"] == "Blend"
                    and r["plan"] == plan["train"], f"training shard {key}")
            check_log(method, r["log"])
            net = tr.setup(method, prior, seed, r["variant"])
            require(tr.initialization(net) == r["init"], f"initialization {key}")
            common.add(r["init"])
            indices, sha = draws, signature
            if method == "Clean":
                indices, sha = ds.indices(train, seed, corrections=False)
                np.testing.assert_array_equal(draws[:, :112], indices[:, :112])
                np.testing.assert_array_equal(draws[:, 128:], indices[:, 128:])
            require(sha == r["draw"] and indices.shape == (900, 192), f"training draw {key}")
            path = tr.WEIGHTS/(key+".pt")
            verified(path, r["sha"])
            require(all(j["weights"] == r["sha"] for j in plan["jobs"] if j["key"] == key),
                    f"weight version {key}")
            if seed == SEEDS[0]:
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                batch = {k: v[indices[0]] for k, v in matrices.items()}
                probes[method] = gradient_probe(net, batch)
        require(len(common) == 1, f"unmatched common initialization {seed}")
        print("verified training seed", seed, flush=True)
    return dict(models=len(keys), seeds=list(SEEDS), steps=900, batch=192, gradient_seed=681,
                verified_draws=len(keys), optimizer_steps_executed=0, data=ds.report(train)), probes

def score_replay(job, actor, anchors):
    """Recreate causally aligned observations and replay the action and safety paths."""
    import numpy as np
    import torch
    from assess67 import native_error
    from audit66 import evaluate, ROOT
    from pick51 import project
    from tempo70 import Progress

    folder = ROOT/job["run"]
    record = evaluate(job)  # re-scores all physical steps and checks actual/past sent histories
    require(read(folder/"config.json")["job"] == job, "simulation config drift")
    with np.load(folder/"deployed.npz") as z, np.load(folder/"decisions.npz") as decisions:
        recorded = {k: z[k] for k in INPUTS}
        logged, decoded, sent, native, ref = (z[k] for k in ("raw", "decoded", "sent", "native", "affine"))
        expected = decisions["index"], decisions["unit"]
        np.testing.assert_allclose(decisions["correction"] + ref, logged, atol=1.e-6, rtol=0.)
    require(logged.shape == decoded.shape == sent.shape == (10, 114, 5, 14), "wrong packet shape")
    first = anchors.setdefault(job["anchor"], {k: v[:, 0].copy() for k, v in recorded.items()})
    for k in INPUTS:
        np.testing.assert_allclose(recorded[k][:, 0], first[k], atol=1.e-6, rtol=0.)
    with np.load(folder/"state.npz") as state:
        prev = state["commands"][19]
        error = native_error(native, sent, state["links"][20:, :, 0])
    require(np.isfinite(error).all() and all(a < b for a, b in zip(error, (.01, .001, .00001))),
            f"simulator command mismatch {error}")
    with torch.inference_mode():
        b = {k: torch.as_tensor(v, dtype=torch.long if k in ("ids", "skills") else torch.float32)
             for k, v in recorded.items()}
        if "tempo" in job:
            estimator = Progress(job["tempo"])
            progress = []
            for q in range(114):
                args = [b[k][:, q] for k in ("robot", "prev", "ids", "goals")]
                progress.append(estimator.update(args[2], actor.stage(*args)))
            b["ids"], b["skills"] = (torch.stack(v, dim=1) for v in zip(*progress))
        values = {k: v.flatten(0, 1) for k, v in b.items()}
        result, _, _, _, mixed = actor(**values)
        for a, e in zip(actor.progress, expected):
            np.testing.assert_array_equal(a.reshape(e.shape).numpy(), e)
        predicted = result.numpy().reshape(logged.shape)
        # CPU/A10 float32 replay check only. The physical scorer keeps its original tolerances.
        np.testing.assert_allclose(mixed.numpy().reshape(ref.shape), ref, atol=1.e-5, rtol=1.e-5)
        np.testing.assert_allclose(predicted, logged, atol=1.e-4, rtol=1.e-4)
    trace = [json.loads(line) for line in (folder/"trace.jsonl").read_text().splitlines()]
    require(len(trace) == 1180, "wrong observation count")
    reasons = Counter()
    for i in range(10):
        last = prev[i]
        replay = []
        for q in range(114):
            step, flags = project(last, decoded[i, q])
            last = step[-1]
            replay.append(step)
            row = trace[(q+4)*10+i]
            require((row["q"], row["i"], row["safe"]) == (q+4, i, flags), "projection flag mismatch")
            for f in flags:
                reasons.update(set(f))
        np.testing.assert_allclose(np.stack(replay), sent[i], atol=1.e-7, rtol=0.)
    return record, reasons, float(np.max(np.abs(predicted-logged))), error


def worklist(root, plan):
    from clock70 import jobs
    pilot = read(root/"logs/v055f_design.json")
    dev = read(root/"logs/v055c_design.json")["seeds"]["dev"]
    for rank in pilot["ranks"]:
        for job in rank[:3]:
            require(job["seeds"] == dev, "pilot layout drift")
            yield "pilot", job
    for job in plan["jobs"]:
        yield ("clean" if job["policy"] == "Clean" else "main"), job
    for i in range(4):
        for job in jobs("timing", i):
            yield "timing", job


def execution(root, plan):
    from deploy68 import Tap
    import numpy as np
    jobs = list(worklist(root, plan))
    require(len({j["run"] for _, j in jobs}) == len(jobs) == 120, "duplicate job")
    report = root/"runs/v055g_report"
    timing = read(report/"timing.json")["rows"]
    timing_index = {(r["group"], r["seed"]): r for r in timing}
    require(len(timing_index) == len(timing) == 120, "timing panel")
    pilot = root/"runs/v055f_pilot"
    anchors = {}
    weights = {}
    panels = {}
    active = None
    for ix, (kind, job) in enumerate(sorted(jobs, key=lambda j: j[1]["key"]), 1):
        key = job["key"]
        if active != key:
            actor = Tap(job, "cpu").net
            weights[key] = job["weights"]
            active = key
        require(weights[key] == job["weights"], "inconsistent checkpoint across layouts")
        try:
            record, reasons, maximum, error = score_replay(job, actor, anchors)
        except Exception as exc:
            raise RuntimeError(f"execution replay failed in {job['run']}") from exc
        rows = record["rows"]
        if kind == "timing":
            for r in rows:
                snapshot = timing_index[job["tempo"], r["seed"]]
                for metric in ("native", "passed", "event", "bridge"):
                    require(r[metric] == snapshot[metric], f"timing score mismatch {metric}")
        else:
            saved = (pilot if kind == "pilot" else report)/(job["run"]+".json")
            require(read(saved) == record, f"physical replay mismatch {saved.name}")
        data = panels.setdefault(kind, dict(episodes=0, packets=0, bridge=0, edit_steps=0,
                    policy_failures=0, empty_grasps=0, task_edits=0, max_actor_error=0.,
                    max_native_mm_deg_jaw=[0.]*3, safety_flags=Counter()))
        data["episodes"] += len(rows)
        data["packets"] += len(rows)*114
        data["bridge"] += sum(r["bridge"] for r in rows)
        data["edit_steps"] += sum(r["edit_steps"] for r in rows)
        data["policy_failures"] += sum(not r["bridge"] for r in rows)
        data["empty_grasps"] += sum(v["empty"] for r in rows for v in r["pieces"].values())
        data["safety_flags"].update(reasons)
        data["max_actor_error"] = max(data["max_actor_error"], maximum)
        data["max_native_mm_deg_jaw"] = np.maximum(data["max_native_mm_deg_jaw"], error).tolist()
        # Any unaccounted command edit was rejected in score_replay.
        if ix == 1 or ix % 5 == 0:
            print("verified Isaac shards", ix, "/", len(jobs), job["run"], flush=True)
    require({k: d["episodes"] for k, d in panels.items()} ==
            dict(pilot=120, main=960, clean=40, timing=80), "incomplete Isaac runs")
    require(len(weights) == 37, "missing model")
    return panels, weights


def audit(root):
    require(__debug__, "frozen evaluators require Python assertions")
    split, sources = frozen(root)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import screen69
    torch.set_num_threads(2)
    torch.manual_seed(681)
    plan = read(root/"logs/v055g_screen.json")
    require(screen69.protocol() == plan, "weight, code, layout, or timing drift")
    fit, probes = training(root, plan)
    panels, weights = execution(root, plan)
    return dict(status="PASS", protocol_sha256=FINGERPRINTS["logs/v055g_screen.json"],
                inputs=INPUTS, split=split, source_sha256=sources, weights=weights,
                training=fit, modules=probes, execution=panels, device="cpu",
                limitations=[
                    "Gradient probes replay one first draw per group at seed 681 using final "
                    "weights, FP32, no augmentation. They cannot recover the historical GPU gradients.",
                    "Inference replay starts from archived visual embeddings and observed goals. "
                    "It does not independently reconstruct image timestamps from raw camera data.",
                    "The fixed color/arm dispatch and reference precede the safety projector. "
                    "Task edits count unexplained differences after decoding, not use of this prior.",
                    "Forward and inverse heads supervise training only. No autonomous recovery, "
                    "robot, H-JEPA, cross-task or deployment-speed claim."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directory = os.getenv("HJ_TASK_DIR")
    parser.add_argument("--out", type=Path, default=Path(directory)/"isaac.json" if directory else None,
                        required=not directory)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    require(root == ARCHIVE, "only the A10 primary project is supported")
    path = args.out.resolve()
    require(path.is_relative_to(root/"runs") and path.suffix == ".json" and not path.exists(),
            "new JSON receipt under the project runs directory required")
    path.parent.mkdir(parents=True, exist_ok=True)
    result = audit(root)
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    print("PASS", path, flush=True)


if __name__ == "__main__":
    main()
