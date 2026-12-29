"""Frozen motion service for controller59. Check all twelve decoders on CPU with --check."""
import contextlib
import json
import os
import sys

import numpy as np
import torch

from endpoint58 import endpoint, world_endpoint, require
from worker54 import (ROOT, OUT, BASE, Agent, amp, av, backbone, cv2, encode, load,
                      packet, prepare_frame, recover, restore, rgb, seed, sha, world)

SOURCES = ("Full", "Head", "BC", "End")
SEEDS = (601, 602, 603)
FIELDS = ("u", "A", "retry", "color", "base", "target", "visible", "state")


def checkpoint(source, sd):
    """Resolve one immutable source and load only after verifying its manifest."""
    require(source in SOURCES and sd in SEEDS, "invalid SOURCE59 or SD59")
    fit = load(ROOT/"runs/v053_fit/summary.json")
    info = fit["config"]
    require(sha(OUT/"norm.json")==info["norm"] and sha(BASE/"intact/best.pt")==info["encoder"],
            "normalization or visual encoder mismatch")
    for key in ("net54.py","net53.py","space53.py"):
        require(sha(ROOT/"src"/key)==info["code"][key], f"source mismatch {key}")
    key = f"{source}_{sd}"
    end = source == "End"
    if end:
        path = ROOT/"weights/v054b"/(key+".pt")
        record = (load(ROOT/"runs/v054b_endpoint/summary.json") if sd == 601 else
                  load(ROOT/"runs/v054c_endpoint/summary.json")["metrics"][key])
        cfg = record["config"]
        require(record["name"]==key and cfg["seed"]==sd and cfg["draws_sha256"]==info["draws"][str(sd)]
                and cfg["source_sha256"]==sha(ROOT/"src/endpoint58.py"),"endpoint protocol mismatch")
    else:
        path = ROOT/"weights/v053"/(key+".pt")
        record = fit["metrics"][key]
    digest = sha(path)
    require(digest == record["sha256"],f"weight mismatch {path}")
    ck = torch.load(path,map_location="cpu",weights_only=True)
    require(ck["version"]=="v053" and ck["seed"]==sd and ck["group"]==("BC" if end else source),
            f"incorrect group/seed {key}")
    require(bool(ck.get("endpoint_only",False))==end and (not end or ck["supervised_step"]==5),
            "endpoint marker mismatch")
    return ck,digest


class Model59:
    def __init__(self,source,sd,*,cpu_check=False):
        self.source, self.sd = source, int(sd)
        ck, self.sha = checkpoint(source,self.sd)
        seed()
        cv2.setNumThreads(1)
        self.device = "cpu" if cpu_check else "cuda"
        if cpu_check:
            # Check the learned decoder on cached validation features only.
            self.model = Agent().requires_grad_(False).eval()
        else:
            self.vision = backbone()
            self.model = restore(Agent,BASE/"intact").requires_grad_(False).eval()
        self.head = recover(self.model.control,ck)

    def tensor(self,v):
        return torch.as_tensor(v,device=self.device,dtype=torch.float32)

    @torch.inference_mode()
    def decode(self,items,z):
        # Match the float32 feature construction in worker54, and the original
        # unrounded measured state used in worker55's world-frame conversion.
        data = {k:np.asarray([x[k] for x in items]) for k in FIELDS}
        features = {k:v.astype(np.float32 if k in ("base","target","state") else np.int64)
                    for k,v in data.items()}
        canonical, context, _ = packet(features)
        extra = [self.tensor([x[k] for x in items]) for k in ("anchor","prev","x")]
        inputs = (z,*extra,self.tensor(canonical),self.tensor(context))
        if self.source == "End":
            # Return one endpoint. The controller owns interpolation, limits and feedback.
            raw = endpoint(self.head,*inputs).float().cpu().numpy().astype(float)
            command = world_endpoint(data,raw)
            meta = {}
            shape = (len(items),7)
        else:
            pred,revision = self.head(self.model.control,*inputs)
            raw = pred.float().cpu().numpy().astype(float)
            command, origin, _ = world(data,raw,None)
            free = features["base"] + revision.float().cpu().numpy().astype(float)*.05
            meta = dict(origin=origin.tolist(),unclipped_origin=free.tolist())
            shape = (len(items),5,7)
        require(raw.shape==command.shape==shape and np.isfinite(raw).all() and np.isfinite(command).all(),
                "invalid right-arm predictions")
        return dict(raw=raw.tolist(),arm_cmd=command.tolist(),**meta)

    @torch.inference_mode()
    def infer(self,items):
        images = np.stack([prepare_frame(av.VideoFrame.from_ndarray(np.ascontiguousarray(im),format="rgb24"))
                           for x in items for im in rgb(x["rgb"])])
        with amp():
            z = self.model.encoder(encode(self.vision,images).reshape(len(items),3,384),
                                   self.tensor([x["zstate"] for x in items])).float()
        return self.decode(items,z)


def check():
    """Reload twice. Exercise approach, check and retry with the same online decoder."""
    torch.set_num_threads(2)
    root = ROOT/"cache/v053"
    metadata = load(root/"metadata.json")
    require(sha(root/"val.npz")==metadata["files"]["val.npz"],"validation file changed")
    with np.load(root/"val.npz",allow_pickle=False) as rows:
        idx = [int(np.flatnonzero(mask)[0]) for mask in
               (rows["u"]==0, rows["u"]>=rows["A"]+11, rows["retry"]==1,
                (rows["color"]==2)&(rows["u"]>=rows["A"]+11))]
        items = [{k:rows[k][i].tolist() for k in (*FIELDS,"anchor","prev","x")} for i in idx]
        z = torch.as_tensor(rows["z"][idx],dtype=torch.float32)
    for source in SOURCES:
        outputs = []
        for sd in SEEDS:
            first = Model59(source,sd,cpu_check=True)
            result = first.decode(items,z)
            other = Model59(source,sd,cpu_check=True)
            require(first.sha==other.sha and other.decode(items,z)==result,"prediction changed on reload")
            require(all(result!=previous for previous in outputs), "seed not changing predictions")
            outputs.append(result)
            print(source, sd, first.sha, np.asarray(result["arm_cmd"]).shape, "reload OK",flush=True)


def main():
    if sys.argv[1:]==["--check"]:
        check()
        return
    out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        model = Model59(os.environ["SOURCE59"],int(os.environ["SD59"]))
        print(json.dumps(dict(ready=True,sha=model.sha)),file=out,flush=True)
        for line in sys.stdin:
            print(json.dumps(model.infer(json.loads(line)),allow_nan=False),file=out,flush=True)


if __name__=="__main__":
    main()
