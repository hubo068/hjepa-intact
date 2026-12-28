"""Index ManipArena episodes and freeze partitions before any fitting."""
import collections
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from replay import grip_events, replay

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/real/execution_reasoning/put_blocks_to_color"
OUT = ROOT / "artifacts/v01"
CAMS = ["observation.images." + name + "Img" for name in ("face", "left", "right")]
SEED = 20261226
RPY = [3, 4, 5, 10, 11, 12]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def paths(ep):
    stem = f"episode_{ep:06d}"
    return (DATA / f"data/chunk-000/{stem}.parquet",
            [DATA / f"videos/chunk-000/{c}/{stem}.mp4" for c in CAMS])


def arrays(ep):
    table = pq.read_table(paths(ep)[0], use_threads=False)
    n = len(table)
    if not (np.all(table["episode_index"].to_numpy() == ep)
            and np.array_equal(table["frame_index"].to_numpy(), np.arange(n))):
        raise ValueError(f"Invalid episode or frame index at {ep}")
    t = table["timestamp"].to_numpy()
    s, a = [np.stack(table[k].to_numpy()) for k in ("observation.state", "action")]
    if s.shape != (n, 56) or a.shape != s.shape or not np.isfinite([s, a]).all():
        raise ValueError(f"Shape or numeric error at {ep}")
    if not np.allclose(t, np.arange(n) / 20., atol=5e-6, rtol=0):
        raise ValueError(f"Unexpected timestamps at {ep}")
    return s, a, t


def inspect(ep):
    s, a, t = arrays(ep)
    n = len(t)
    tails, errors, dims = [], [], []
    for p in paths(ep)[1]:
        with av.open(str(p)) as f:
            stream = f.streams.video[0]
            dims.append(f"{stream.width}x{stream.height}")
            if min(stream.width,stream.height) <= 0 or stream.average_rate != 20:
                raise ValueError((p,dims[-1],stream.average_rate))
            pts = sorted(x.pts for x in f.demux(stream) if x.pts is not None)
            if len(pts) < n or len(set(pts)) != len(pts):
                raise ValueError(f"{p} expected {n} got {len(pts)}")
            tails.append(len(pts) - n)
            errors.append(float(np.abs(np.array(pts[:n])*float(stream.time_base) - t).max()))
            if errors[-1] > 0.5/20:
                raise ValueError(f"Misaligned timestamps {p} {errors[-1]}")
    row = dict(id=ep, frames=n, dimensions=dims, video_tail=tails, max_pts_error=max(errors),
               action_equal_next_state=bool(np.array_equal(a[:-1, :14], s[1:, :14])),
               max_error_shifted=float(np.abs(a[:-1,:14]-s[1:,:14]).max()),
               wraps=int((np.abs(np.diff(s[:,RPY], axis=0)) > np.pi).sum()))
    return row


def run():
    info = load(DATA/"meta/info.json")
    meta = [json.loads(line) for line in (DATA/"meta/episodes.jsonl").read_text().splitlines()]
    assert len(meta) == info["total_episodes"] == 451 and info["fps"] == 20
    assert sorted(m["episode_index"] for m in meta) == list(range(451))
    seq = list(range(451))
    random.Random(SEED).shuffle(seq)
    splits = dict(train=sorted(seq[:361]), val=sorted(seq[361:406]), test=sorted(seq[406:]))
    manifest = dict(seed=SEED, task=DATA.name, partitions=splits,
                    meta_sha256=hashlib.sha256((DATA/"meta/episodes.jsonl").read_bytes()).hexdigest())
    split_path = OUT/"split.json"
    if split_path.exists() and load(split_path) != manifest:
        raise ValueError("Existing split is different")
    save(split_path, manifest)
    print("Indexing all episodes and video packet timestamps")
    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(inspect, range(len(meta))))
    assert sum(x["frames"] for x in records) == info["total_frames"]
    assert all(records[x["episode_index"]]["frames"] == x["length"] for x in meta)
    save(OUT/"inventory.json", records)
    train, events, arms = [], {}, collections.Counter()
    for ep in splits["train"]:
        s, a, _ = arrays(ep)
        train.append((s, a))
        g = events[ep] = grip_events(s)
        arms["+".join(k for k in ("left","right") if g[k]["active"]) or "neither"] += 1
    s, a = [np.concatenate(xs).astype("float64") for xs in zip(*train)]
    norm = {name: dict(mean=x[:,:14].mean(0).tolist(), std=x[:,:14].std(0).clip(1e-6).tolist())
            for name, x in (("state",s),("action",a))}
    save(OUT/"norm.json", norm)
    save(OUT/"events.json", events)
    sizes = {k: {str(shift): sum(records[i]["frames"]-shift for i in ids)
                 for shift in (0,4,20,35)} for k, ids in splits.items()}
    summary = dict(episodes=len(records), total_frames=info["total_frames"], videos=3*len(records),
                   resolutions={c:collections.Counter(r["dimensions"][k] for r in records) for k,c in enumerate(CAMS)},
                   trailing_video_frames_histogram=collections.Counter(v for r in records for v in r["video_tail"]),
                   max_pts_error_seconds=max(x["max_pts_error"] for x in records),
                   episodes_equal_next_state=sum(r["action_equal_next_state"] for r in records),
                   max_shifted_error=max(r["max_error_shifted"] for r in records),
                   train_abs_error_same_row=np.abs(a[:,:14]-s[:,:14]).mean(0).tolist(),
                   train_rpy_wraps=sum(records[i]["wraps"] for i in splits["train"]),
                   train_std_all=s.std(0).tolist(), train_min=s.min(0).tolist(), train_max=s.max(0).tolist(),
                   train_gripper_activity=arms,
                   train_both_high_episodes=sum(x["both_high_frames"]>0 for x in events.values()),
                   train_both_high_frames=sum(x["both_high_frames"] for x in events.values()),
                   N_minus_shift=sizes,
                   sim_episodes_from_metadata=load(ROOT/"data/sim/put_blocks_to_color/meta/info.json")["total_episodes"])
    save(OUT/"audit.json", summary)
    print(json.dumps(summary))


def render():
    events = load(OUT/"events.json")
    picks = []
    for left, right in [(False,True), (True,False), (True,True)]:
        for i,e in events.items():
            if (e["left"]["active"], e["right"]["active"]) == (left,right):
                picks.append(int(i))
                break
    for i in reversed(list(events)):
        if len(picks) >= 3:
            break
        if int(i) not in picks:
            picks.append(int(i))
    for ep in picks:
        summary = replay(paths(ep)[1], *arrays(ep), OUT/f"review_{ep:03d}")
        save(OUT/f"review_{ep:03d}.json", summary)
        print(ep,summary)


if __name__ == "__main__":
    if "replay" in sys.argv:
        render()
    else:
        run()
