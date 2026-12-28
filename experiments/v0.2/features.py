"""Frozen, shared DINO ViT-S/16 features. Cache train and validation only."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import hashlib
import time

import torch
import av
import numpy as np
import timm

from audit import ROOT, OUT, paths, load, save, CAMS

CACHE = ROOT/"cache/dino_s16_rgb224_v1"
WEIGHT = ROOT/"weights/dino.safetensors"
SHA = "8d4795b8e4e327c6d841e15a2e3e6d88c45346256a43f8cdae8c26d92c806f7a"


def decode(file, n):
    rgb = np.full((n,224,224,3), 114, np.uint8)
    with av.open(str(file)) as vid:
        vid.streams.video[0].thread_count = 1
        for i, frame in enumerate(vid.decode(video=0)):
            if i >= n:
                break
            if abs(frame.time - i / 20.) > .025:
                raise ValueError((file, i, frame.time))
            scale = 224/max(frame.width,frame.height)
            w,h = round(frame.width*scale), round(frame.height*scale)
            x,y = (224-w)//2,(224-h)//2
            rgb[i,y:y+h,x:x+w] = frame.reformat(width=w, height=h, format="rgb24",
                                                interpolation="BILINEAR").to_ndarray()
        else:
            if i+1 < n:
                raise ValueError(f"Short video {file}")
    return rgb


def backbone():
    if hashlib.sha256(WEIGHT.read_bytes()).hexdigest() != SHA:
        raise ValueError("DINO checkpoint failed checksum")
    return timm.create_model("vit_small_patch16_224.dino", num_classes=0,
                             checkpoint_path=str(WEIGHT)).eval().cuda().requires_grad_(False)


def encode(model, rgb):
    x = torch.as_tensor(rgb, device="cuda").permute(0,3,1,2).float()/255.
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x).half()


def cache_path(ep):
    return CACHE/f"{ep:06d}.npy"


@torch.inference_mode()
def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    audit = load(OUT/"audit.json")
    nframes = [x["frames"] for x in load(OUT/"inventory.json")]
    ids = load(OUT/"split.json")["partitions"]
    episodes = ids["train"] + ids["val"]
    config = dict(model="vit_small_patch16_224.dino", sha256=SHA, resize="av bilinear 224 RGB letterbox 114",
                  layout="time,camera,384", cameras=CAMS, dtype="float16",
                  compute="bf16", av=av.__version__, timm=timm.__version__, torch=torch.__version__,
                  split_hash=hashlib.sha256((OUT/"split.json").read_bytes()).hexdigest())
    if (CACHE/"config.json").exists():
        assert load(CACHE/"config.json") == config
    save(CACHE/"config.json",config)
    start = time.monotonic()
    total = 0
    queue = deque()
    # Fork CPU decoders before initializing CUDA. Isolate libav from GPU runtime threads.
    with ProcessPoolExecutor(10, mp_context=mp.get_context("fork")) as pool:
        todo = iter([i for i in episodes if not cache_path(i).exists()])
        def enqueue():
            ep = next(todo,None)
            if ep is not None:
                queue.append((ep,[pool.submit(decode, p, nframes[ep]) for p in paths(ep)[1]]))
        for _ in range(6):
            enqueue()
        print("Starting DINO",flush=True)
        model = backbone()
        print("DINO ready",flush=True)
        while queue:
            ep, views = queue.popleft()
            enqueue()
            vecs = []
            for view in views:
                frames = view.result()
                vecs.append(torch.cat([encode(model, frames[i:i+256]) for i in range(0,len(frames),256)]))
            out = torch.stack(vecs,dim=1).cpu().numpy()
            assert out.shape == (nframes[ep], 3, 384) and np.isfinite(out).all()
            file = cache_path(ep)
            with file.with_suffix(".part").open("wb") as f:
                np.save(f, out, allow_pickle=False)
            file.with_suffix(".part").replace(file)
            total += len(out)*3
            print(f"ep={ep} images={total} speed={total/(time.monotonic()-start):.0f}/s")
    for i in episodes:
        x = np.load(cache_path(i), mmap_mode="r")
        if x.shape != (nframes[i],3,384) or x.dtype != np.float16 or not np.isfinite(x).all():
            raise ValueError(i)
    count = sum(nframes[i] for i in episodes)
    assert count == sum(audit["N_minus_shift"][k]["0"] for k in ("train","val"))
    save(CACHE/"complete.json",dict(episodes=len(episodes),frames=count,images=3*count,config=config))


if __name__ == "__main__":
    run()
