"""LeWM PushT mechanism pilot. This module has no environment or model code.

Local preparation from the first Lance fragment requires pylance 12.0.0 and
pyarrow 22.0.0. The resulting archive needs only numpy and Pillow. No download
is implicit. See SOURCE for the versioned public object. The converter's
JPEGs are not byte-identical to the original HDF5 RGB arrays.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

REVISION = "f15d59fd877b9556445a1209b2bc08891547380c"
FRAGMENT = "11010000110000001011011033b78942a0960ffa8f0543814b.lance"
SOURCE = ("https://huggingface.co/datasets/librakevin/lewm-pusht/resolve/"
          + REVISION + "/pusht_expert_train.lance/data/" + FRAGMENT)
ORIGINAL = "https://huggingface.co/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850"
GROUP = 101
ROOTS = 80
SEED = 90017
SPAN = 40
FIELDS = ("episode", "step", "source_row", "action", "pixels", "offsets")
PAYLOAD = "d17020f82115813b3854beba304450b7fbe73b7ff8475fee389951894dcd2931"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def fingerprint(d):
    """Bind inputs including every JPEG, independent of the archive container."""
    h = hashlib.sha256()
    for k in FIELDS:
        values = np.ascontiguousarray(d[k])
        h.update(str((k, values.dtype.str, values.shape)).encode("ascii"))
        h.update(memoryview(values).cast("B"))
    return h.hexdigest()


def split_ids():
    # The fragment has contiguous blocks of 101 similar demonstrations.
    # Keep only the first full episode of each block. Never split variants.
    ids = np.random.default_rng(SEED).permutation(ROOTS) * GROUP
    return {"train": np.sort(ids[8:]), "val": np.sort(ids[:8])}


def _boundaries(d):
    e = d["episode"]
    starts = np.flatnonzero(np.r_[True, e[1:] != e[:-1]])
    ends = np.r_[starts[1:], len(e)]
    return starts, ends


def _verify(d):
    e = d["episode"]
    n = len(e)
    for k in ("episode", "step", "source_row"):
        require(d[k].shape == (n,) and d[k].dtype == np.int64, k)
    require(d["action"].shape == (n, 2) and d["action"].dtype == np.float32
            and np.isfinite(d["action"]).all(), "action rows")
    require(d["pixels"].dtype == np.uint8 and d["pixels"].ndim == 1, "JPEG bytes")
    ix = d["offsets"]
    require(ix.shape == (n+1,) and ix.dtype == np.int64 and ix[0] == 0
            and ix[-1] == len(d["pixels"]) and (np.diff(ix) > 0).all(), "JPEG offsets")
    starts, ends = _boundaries(d)
    require(np.array_equal(e[starts], np.arange(ROOTS)*GROUP), "unexpected or repeated episode")
    require((ends-starts >= SPAN).all(), "too short")
    require((np.diff(d["source_row"]) > 0).all(), "source order")
    for a,b in zip(starts,ends):
        require(np.array_equal(d["step"][a:b], np.arange(b-a)), "discontinuous step")
        require((np.diff(d["source_row"][a:b]) == 1).all(), "discontinuous source rows")
    require(fingerprint(d) == PAYLOAD, "PushT payload mismatch")


def normalize(d):
    train = np.isin(d["episode"], split_ids()["train"])
    values = d["action"][train]
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)
    require(np.isfinite([mean, std]).all() and (std > 0).all(), "invalid train statistics")
    return mean, std


def load(path):
    with np.load(path, allow_pickle=False) as z:
        require(sorted(z.files) == sorted(FIELDS), "unexpected schema")
        d = {k:z[k] for k in FIELDS}
    _verify(d)
    d["mean"], d["std"] = normalize(d)
    return d


def indices(d, split):
    if split not in ("train", "val"):
        raise ValueError("expected train or val")
    # Match stable-worldmodel 0.1.0 TrajectoryDataset span=8*5. Observations
    # 0,5,...,35 supervise seven transitions. Rows 35..39 do not label an 8th.
    valid = split_ids()[split]
    a, b = _boundaries(d)
    return np.concatenate([np.arange(i,j-SPAN+1,dtype=np.int64)
                           for i,j in zip(a,b) if d["episode"][i] in valid])


def _frame(d, i):
    lo, hi = d["offsets"][i:i+2]
    with Image.open(BytesIO(d["pixels"][lo:hi])) as im:
        require(im.format == "JPEG" and im.mode == "RGB" and im.size == (224,224), "invalid frame")
        return np.asarray(im).transpose(2,0,1)


def batch(d, starts):
    ix = np.asarray(starts)
    require(ix.ndim == 1 and len(ix) and ix.dtype.kind in "iu", "integer start indices")
    require((ix >= 0).all() and (ix <= len(d["episode"])-SPAN).all(), "clip out of bounds")
    ix = ix.astype(np.int64)
    episode = d["episode"][ix]
    require(np.array_equal(episode, d["episode"][ix+SPAN-1]), "clip crosses episode")
    step = d["step"][ix]
    rows = ix[:,None] + np.arange(35)
    mu, sigma = d["mean"], d["std"]
    actions = ((d["action"][rows]-mu)/sigma).reshape(-1,7,5,2)
    prev = np.empty_like(actions)
    # Only unavailable primitive actions use raw zeros. Never read another
    # episode, never insert this transition's label into its own history.
    prior = np.zeros((len(ix),5,2), np.float32)
    for j,start in enumerate(ix):
        n = min(int(step[j]),5)
        if n:
            prior[j,5-n:] = d["action"][start-n:start]
    prev[:,0] = (prior-mu)/sigma
    prev[:,1:] = actions[:,:-1]
    images = np.empty((len(ix),8,3,224,224), np.uint8)
    for j,start in enumerate(ix):
        for k in range(8):
            images[j,k] = _frame(d,start+5*k)
    return dict(images=images, actions=actions, prev=prev, episode=episode, step=step,
                mean=mu.copy(), std=sigma.copy())


def provenance(path):
    d = load(path)
    return dict(source=SOURCE, hdf5=ORIGINAL, payload=PAYLOAD, archive=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                split_seed=SEED, rows=len(d["episode"]), mean=d["mean"].tolist(), std=d["std"].tolist(),
                source_block=GROUP, span=SPAN, frameskip=5, ddof=1,
                split={k:dict(ids=v.tolist(), rows=int(np.isin(d["episode"],v).sum()),
                              windows=len(indices(d,k))) for k,v in split_ids().items()})


def extract(fragment):
    """Read only the chosen rows. No state or proprioception enters the cache."""
    from lance.file import LanceFileReader
    reader = LanceFileReader(str(fragment), columns=["episode_idx","step_idx","action"])
    require(reader.num_rows() == 1048576, "unexpected first Lance fragment")
    table = reader.read_range(0, reader.num_rows()).to_table()
    e = table["episode_idx"].to_numpy()
    s = table["step_idx"].to_numpy()
    action = table["action"].combine_chunks().values.to_numpy().reshape(-1,2)
    starts = np.r_[0, np.flatnonzero(np.diff(e))+1]
    ends = starts[1:]
    sizes = np.diff(starts)[:ROOTS*GROUP].reshape(ROOTS,GROUP)
    require((np.ptp(sizes,axis=1)==0).all(), "episode grouping differs")
    ix = np.arange(ROOTS)*GROUP
    rows = np.concatenate([np.arange(starts[i],ends[i]) for i in ix])
    image_reader = LanceFileReader(str(fragment), columns=["pixels"])
    frames = []
    for i in ix:
        images = image_reader.read_range(int(starts[i]),int(ends[i]-starts[i])).to_table()
        frames.extend(images["pixels"].to_pylist())
    raw = np.frombuffer(b"".join(frames), np.uint8)
    offsets = np.cumsum([0]+[len(v) for v in frames], dtype=np.int64)
    return dict(episode=e[rows].astype(np.int64), step=s[rows].astype(np.int64),
                source_row=rows.astype(np.int64), action=action[rows].astype(np.float32),
                pixels=raw, offsets=offsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="private NPZ archive")
    parser.add_argument("--prepare", type=Path, help="path of the public first Lance fragment")
    opt = parser.parse_args()
    if opt.prepare:
        d = extract(opt.prepare)
        _verify(d)
        for i in range(len(d["episode"])):
            _frame(d, i)
        with opt.path.open("xb") as stream:
            np.savez(stream, **{k:d[k] for k in FIELDS})
    print(json.dumps(provenance(opt.path), sort_keys=True))


if __name__ == "__main__":
    main()
