"""Offline V0.5 phase-memory probe on fixed train/val demonstrations.

The target is agreement with the causal V0.4 tracker, including its unknown
class. It is not hand-labelled phase accuracy or evidence of object placement.
Neither the tracker outputs nor expert actions enter the learned features.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from phase04 import PhaseTracker, STAGES


NAMES = (*STAGES, "unknown")
MODES = {"single": 1, "two": 2, "five": 5}
SEEDS = (501, 502, 503)
EPOCHS, BATCH = 18, 512
WIDTH = 38  # robot pose and gripper, front detections, both wrist colour scores


def causal(x, length):
    """Build one trajectory at a time. Leading padding has no valid lag bit."""
    x = np.asarray(x, dtype=np.float32)
    if length not in MODES.values() or x.ndim != 2 or x.shape[1] != WIDTH or not len(x):
        raise ValueError("Invalid history length or observation sequence")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite inputs")
    # All ablations have the same number of trainable parameters. Differences
    # are current minus past measurements, with disabled lags entirely zero.
    out = np.zeros((len(x), WIDTH + 4*(WIDTH+1)), dtype=np.float32)
    out[:, :WIDTH] = x
    for lag in range(1, length):
        at = WIDTH+(lag-1)*(WIDTH+1)
        out[lag:, at:at+WIDTH] = x[lag:]-x[:-lag]
        out[lag:, at+WIDTH] = 1.
    return out


def phase_code(v):
    return int(np.argmax(v[:7])) if v[:7].any() else 7


def episode(poses, signals, norm, reset_probe):
    """Recreate the weak labels with a fresh tracker at every boundary."""
    if poses.shape != (len(signals), 14) or signals.shape != (len(poses), 40):
        raise ValueError("Signals must be aligned at 4 Hz")
    tracker = PhaseTracker()
    y, reset = [], []
    for state, row in zip(poses, signals):
        args = (state, row[:18].reshape(3, 2, 3), row[18:24].reshape(2, 3))
        v = tracker.step(*args)
        if not np.array_equal(v[:7], row[24:31]):
            raise ValueError("Cached phase mismatch, check time alignment and reset")
        y.append(phase_code(v))
        if reset_probe:
            reset.append(phase_code(PhaseTracker().step(*args)))
    x = np.column_stack(((poses-norm["mean"])/norm["std"], signals[:, :24]))
    return x, np.array(y, dtype=np.int64), np.array(reset, dtype=np.int64)


def read(split, source, ids, norm, index):
    """Read only the observation and alignment columns from train or val."""
    if split not in ("train", "val"):
        raise ValueError("Unapproved split")
    import pyarrow.parquet as pq
    from audit import paths
    records = []
    cols = ["episode_index", "frame_index", "timestamp", "observation.state"]
    for ep in ids:
        table = pq.read_table(paths(ep)[0], columns=cols, use_threads=False)
        frames = np.arange(len(table))
        if (not np.all(table["episode_index"].to_numpy() == ep)
                or not np.array_equal(table["frame_index"].to_numpy(), frames)
                or not np.allclose(table["timestamp"].to_numpy(), frames/20., rtol=0, atol=5e-6)):
            raise ValueError(f"Episode/time mismatch {ep}")
        poses = np.stack(table["observation.state"].to_numpy()[::5])[:, :14]
        signals = np.load(source/f"{ep:03}.npy", allow_pickle=False)
        records.append(episode(poses, signals, norm, split == "val"))
    obs, labels, reset = zip(*records)
    y = np.concatenate(labels)
    meta = index[split]
    expected = [meta["stages"][s] for s in STAGES] + [meta["unknown"]]
    if (len(ids) != meta["episodes"] or len(y) != meta["ticks"]
            or np.bincount(y, minlength=len(NAMES)).tolist() != expected):
        raise ValueError("Source summary does not match selected trajectories")
    return obs, y, np.concatenate(reset)


def metrics(y, pred, lengths):
    k = len(NAMES)
    if pred.shape != y.shape or sum(lengths) != len(y) or min(lengths) < 1:
        raise ValueError("Length mismatch")
    cm = np.bincount(y*k+pred, minlength=k*k).reshape(k, k)
    good = y == pred
    transitions = np.r_[False, y[1:] != y[:-1]]
    starts = np.cumsum([0]+lengths[:-1])
    transitions[starts] = False
    den = cm.sum(0)+cm.sum(1)
    f1 = 2*cm.diagonal()/np.maximum(den, 1)
    known = y != k-1
    result = dict(accuracy=float(good.mean()), macro_f1=float(f1.mean()),
                  class_f1=dict(zip(NAMES, f1.tolist())), confusion=cm.tolist(),
                  transition_n=int(transitions.sum()),
                  transition_acc=float(good[transitions].mean()) if transitions.any() else None,
                  known_n=int(known.sum()), known_acc=float(good[known].mean()) if known.any() else None)
    return result, np.add.reduceat(good, starts)/np.asarray(lengths)


def paired(after, before):
    """Mean per-trajectory accuracy over matched training seeds. Resample trajectories."""
    delta = (np.asarray(after)-np.asarray(before)).mean(axis=0)
    if delta.ndim != 1:
        raise ValueError("Expected [seed, trajectory]")
    draw = np.random.default_rng(5050).integers(len(delta), size=(10000, len(delta)))
    return dict(delta=float(delta.mean()), wins=int((delta > 0).sum()),
                paired95=np.percentile(delta[draw].mean(1), [2.5, 97.5]).tolist())


def fit(x, y, val, seed, path):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(),
                          nn.Linear(128, 64), nn.GELU(), nn.Linear(64, len(NAMES)))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    inputs, targets = torch.from_numpy(x), torch.from_numpy(y)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(y)).split(BATCH):
            loss = nn.functional.cross_entropy(model(inputs[i]), targets[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    torch.save(model.state_dict(), path)
    with torch.inference_mode():
        return model(torch.from_numpy(val)).argmax(1).numpy()


def main():
    import torch
    from audit import OUT, ROOT, load, save
    from extract04 import partitions, SPLIT_HASH
    torch.set_num_threads(2)
    run = os.environ.get("RUN", "v050_stage")
    if not run.replace("_", "").isalnum():
        raise ValueError("Invalid run name")
    output, weights = ROOT/"runs"/run, ROOT/"weights"/run
    if output.exists() or weights.exists():
        raise FileExistsError("Use a fresh run name")
    source = ROOT/"runs/extract04_20261226_214940"
    ids = partitions()
    index = load(source/"index04.json")
    norms = load(OUT/"norm.json")
    if (index["split_sha256"] != SPLIT_HASH or len(ids["train"]) != 361 or len(ids["val"]) != 45
            or norms != load(ROOT/"runs/train_20261226_183620/input.json")["norm"]):
        raise ValueError("Frozen split or training-only normalization mismatch")
    norm = {k: np.array(v) for k, v in norms["state"].items()}
    tr, target, _ = read("train", source, ids["train"], norm, index)
    va, y, reset = read("val", source, ids["val"], norm, index)
    lengths = list(map(len, va))
    output.mkdir()
    weights.mkdir()
    summary = dict(task="Causal phase imitation, weak labels only", labels=NAMES,
                   confusion_order="rows target, columns prediction", source=source.name,
                   split_sha256=SPLIT_HASH, norm_sha256=hashlib.sha256((OUT/"norm.json").read_bytes()).hexdigest(),
                   modes=MODES, train_ticks=len(target), val_ticks=len(y), episodes={k:len(v) for k,v in ids.items()},
                   seeds=SEEDS, epochs=EPOCHS, batch=BATCH, hz=4,
                   inputs="14 train-normalized measured channels and 24 current visual channels; past deltas and valid bits",
                   reset_every_query=metrics(y, reset, lengths)[0], results={})
    scores, preds = {}, dict(target=y, reset=reset, lengths=lengths, episodes=ids["val"])
    for mode, n in MODES.items():
        x, val = [np.concatenate([causal(seq, n) for seq in group]) for group in (tr, va)]
        scores[mode], rows = [], []
        for seed in SEEDS:
            p = fit(x, target, val, seed, weights/f"{mode}_{seed}.pt")
            row, acc = metrics(y, p, lengths)
            scores[mode].append(acc.tolist())
            rows.append(dict(seed=seed, **row))
            preds[f"{mode}_{seed}"] = p
            print(mode, seed, row["accuracy"], row["macro_f1"], flush=True)
        mean = {k:float(np.mean([r[k] for r in rows]))
                for k in ("accuracy", "macro_f1", "known_acc", "transition_acc")}
        mean["class_f1"] = {name:float(np.mean([r["class_f1"][name] for r in rows])) for name in NAMES}
        summary["results"][mode] = dict(mean=mean, runs=rows)
    summary["paired_episode_accuracy"] = {a+"_minus_"+b: paired(scores[a], scores[b])
        for a, b in (("two", "single"), ("five", "single"), ("five", "two"))}
    np.savez_compressed(output/"predictions.npz", **preds)
    save(output/"episodes.json", dict(val=ids["val"], lengths=lengths, seeds=SEEDS, accuracy=scores))
    save(output/"stages.json", summary)
    print(summary["paired_episode_accuracy"])


if __name__ == "__main__":
    main()
