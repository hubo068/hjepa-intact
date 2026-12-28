"""A10 validation-only replay. No simulator connection; no test episodes."""
from contextlib import ExitStack
import hashlib
import os

import av
import cv2
import numpy as np
import torch

from audit import OUT, ROOT, arrays, load, paths, save
from condition51 import Stream
from extract04 import partitions, SPLIT_HASH
from features import CACHE, backbone, encode
from fit04 import BASE, Signals, signal
from observe import prepare_frame
from phase04 import PhaseTracker
from policy import Agent, restore
import skillfit50 as ref
from train import seed


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def delta(a, b):
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    diff = (a-b).abs()
    return dict(max=float(diff.max()), mean=float(diff.mean()))


def replay_rgb(ep, count, norm, dino):
    """A small independent raw video check including the online RGB conversion."""
    stream, tracker = Stream(norm), PhaseTracker()
    state, _, _ = arrays(ep)
    rows, views = [], []
    with ExitStack() as stack:
        vids = [stack.enter_context(av.open(str(p))) for p in paths(ep)[1]]
        readers = [v.decode(video=0) for v in vids]
        for i in range((count-1)*5+1):
            frames = [next(r) for r in readers]
            if i % 5:
                continue
            if any(abs(f.time-i/20.) >= .025 for f in frames):
                raise ValueError("video alignment")
            imgs = [f.to_ndarray(format="rgb24") for f in frames]
            obs = state[i, :14]
            rows.append(stream.step(obs, signal(imgs, obs, tracker), i/20.))
            views.append(encode(dino, np.stack([
                prepare_frame(av.VideoFrame.from_ndarray(im, format="rgb24")) for im in imgs])))
    return rows, views


def stack(rows):
    return {k: torch.as_tensor(np.stack([r[k] for r in rows]), device="cuda") for k in rows[0]}


def inputs(model, fields, visual):
    out = dict(fields)
    out["z"] = torch.cat([model.encoder(v, s) for v, s in
                          zip(visual.split(512), fields["zstate"].split(512))])
    out["motion"] = (fields["prev"]-fields["anchor"][:, None]).flatten(1)*5
    out["visual"] = visual
    return out


def forward(model, head, level, method, data):
    x = torch.as_tensor(ref.masked(data["x"].cpu().numpy(), level), device="cuda")
    fields = (data["z"], data["anchor"], data["prev"], x)
    batches = zip(*(v.split(512) for v in fields))
    return torch.cat([ref.predict(head, method, model.control, *batch) for batch in batches])


@torch.inference_mode()
def main():
    seed()
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    name = os.environ.get("RUN", "v051_check")
    if not name.replace("_", "").isalnum():
        raise ValueError(name)
    dest = ROOT/"runs"/name
    dest.mkdir(exist_ok=False)
    split = partitions()
    norm = load(OUT/"norm.json")
    source = ROOT/"runs/extract04_20261226_214940"
    manifest = load(ROOT/"runs/v050_skill/skillfit.json")
    if not (len(split["train"]) == 361 and len(split["val"]) == 45
            and norm == load(BASE/"input.json")["norm"]
            and manifest["norm_sha256"] == sha(OUT/"norm.json")
            and manifest["weights_sha256"] == sha(BASE/"intact/best.pt")
            and manifest["columns"] == ref.WIDTHS
            and manifest["split_sha256"] == load(CACHE/"config.json")["split_hash"]
            == load(source/"index04.json")["split_sha256"] == SPLIT_HASH):
        raise ValueError("frozen preprocessing/weights changed")
    model = restore(Agent, BASE/"intact")
    val = Signals("val", source)
    data = ref.prepare(val, dest, "val")
    n = len(val.ids)
    assert n == 5153 and val.episodes == split["val"]
    visual = val.visual[val.ids]
    expected = inputs(model, dict(zstate=val.state[val.ids], anchor=data["anchor"],
                                  prev=data["prev"], x=torch.as_tensor(data["x"], device="cuda")), visual)
    rows = []
    rgb_rows, views, indices = [], [], []
    dino = backbone()
    for j, (ep, size) in enumerate(zip(val.episodes, data["sizes"])):
        if j in (0, 22, 44):
            count = min(16, size)
            rgb, v = replay_rgb(ep, count, norm, dino)
            indices.extend(range(len(rows), len(rows)+count))
            rgb_rows.extend(rgb)
            views.extend(v)
        stream = Stream(norm)
        state = arrays(ep)[0][:5*size:5, :14]
        sig = np.load(source/f"{ep:03}.npy", allow_pickle=False)
        for i, obs in enumerate(state):
            rows.append(stream.step(obs, sig[i], i*.25))
    actual = inputs(model, stack(rows), visual)
    raw = inputs(model, stack(rgb_rows), torch.stack(views))
    rgb_ref = {k: v[indices] for k,v in expected.items()}
    report = dict(episodes=len(val.episodes), windows=n, split_sha256=SPLIT_HASH,
                  norm_sha256=manifest["norm_sha256"], base_sha256=manifest["weights_sha256"],
                  precision="FP32 heads/fusion on same frozen cached views",
                  raw_rgb_note="First 16 packets of validation tracks 0,22,44, decoded RGB then resized, BF16 DINO, FP32 heads. Distinct from cached AV preprocessing.",
                  rgb_windows=len(rgb_rows), rgb_episodes=[val.episodes[i] for i in (0,22,44)],
                  fields={k:delta(v, actual[k]) for k,v in expected.items()},
                  rgb_fields={k:delta(v, raw[k]) for k,v in rgb_ref.items()}, heads={})
    discrete = [38,53,68,83, *range(84,121), 122,123,124, *range(136,148)]
    x, y = actual["x"], expected["x"]
    report["categorical_mismatches"] = int((x[:, discrete] != y[:, discrete]).sum())
    starts = [0,24,84,116,138,149]
    report["blocks"] = {k:delta(x[:, a:b], y[:, a:b])
                        for k,a,b in zip(ref.WIDTHS, starts, starts[1:])}
    for level in ("history", "task", "skill"):
        for method in ("bc", "intact"):
            key = level+"_"+method
            path = ROOT/"weights/v050_skill"/(key+".pt")
            net = ref.head(method).cuda().eval()
            net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True), strict=True)
            p, q, r = (forward(model, net, level, method, d) for d in (expected, actual, raw))
            report["heads"][key] = dict(sha256=sha(path), nparams=sum(a.numel() for a in net.parameters()),
                                         cached=delta(p,q), rgb=delta(p[indices],r),
                                         fp32_mae=float((q-data["y"]).abs().mean()))
    report["passed"] = (report["categorical_mismatches"] == 0
                        and max(report["fields"][k]["max"] for k in ("x","zstate","anchor","prev")) <= 1e-5
                        and max(h["cached"]["max"] for h in report["heads"].values()) <= 1e-4)
    save(dest/"check.json", report)
    print(report, flush=True)
    if not report["passed"]:
        raise RuntimeError("cached replay mismatch")


if __name__ == "__main__":
    main()
