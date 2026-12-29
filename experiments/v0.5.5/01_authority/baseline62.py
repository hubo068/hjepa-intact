"""Frozen A, official sort_blocks. Two consecutive ten-slot panels per run.

From the project root use GPU43=0 bash src/launch62.sh [v055a_...].
This module never trains and never consumes physical labels for control.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


DRAW = 620707
SEEDS = random.Random(DRAW).sample(range(70_000_000,72_000_000),20)
FILES = ("baseline62.py","probe62.py","launch62.sh","auditbase62.py",
         "bench61.py","live61.py","guard61.py","loss60.py","actions60.py",
         "collect60.py","worker60.py","worker59.py","controller59.py","controller58.py",
         "clearance58.py","timing58.py","bench58.py","block57.py","interface57.py",
         "edge56.py","net54.py","net53.py","space53.py","pick51.py","fork56.py",
         "measure57.py","labels60.py","score51.py","run43.py")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path,data):
    with Path(path).open("x",encoding="utf8") as f:
        json.dump(data,f,indent=1,allow_nan=False)


def protocol(root,tag):
    if not re.fullmatch(r"v055a(?:_[A-Za-z0-9_-]+)?",tag):
        raise ValueError("Expected a v055a run label")
    return dict(run=tag,task="sort_blocks",num=10,draw=DRAW,seeds=SEEDS,hz=30,steps=590,
                batches=[f"{tag}_{i:02d}" for i in range(2)],
                source="Full_601",recovery=False,guard="Guard61",project="pick51.project",
                weights=digest(root/"weights/v053/Full_601.pt"),
                code={k:digest(root/"src"/k) for k in FILES})


def prepare(root,tag):
    spec=protocol(root,tag)
    outputs=[root/"runs"/(b+"_"+k) for b in spec["batches"] for k in ("capture","sort")]
    outputs.extend((root/"runs"/(tag+"_report"), root/"logs"/(tag+".exit")))
    if any(p.exists() for p in outputs):
        raise FileExistsError("Use a fresh v055a run label")
    save(root/"logs"/(tag+"_start.json"),spec)
    return spec


def job(root,base,seeds,mode):
    if mode=="capture":
        return dict(mode="capture",op="capture",packets=4,seeds=seeds)
    if mode!="sort":
        raise ValueError(mode)
    anchor=base+"_capture"
    src=root/"runs"/anchor
    return dict(mode="sort",op="record",packets=118,extend=True,source="Full",sd=601,
                time="base",fix="both",edge=True,clearance=True,assist="steady",
                recover=False,fault=False,plus=True,seeds=seeds,anchor=anchor,
                fork_sha=digest(src/"fork.npz"),state_sha=digest(src/"state.npz"),
                tx_sha=digest(src/"tx62.npz"),challenge=[[-1,"none"] for _ in seeds],
                split="fresh",group="A")


def frozen_controller():
    from live61 import Live61
    from timing58 import attitude

    class FrozenA(Live61):
        def choose(self,i,q,state,last,row):
            # Keep the original observation clocks and causal alarm monitor.
            # Returning None prevents both the forced first decision and all
            # subsequent automatic fixed recoveries, even after an alarm.
            alarm=super().choose(i,q,state,last,row)
            row["shadow_alarm"]=None if not alarm else {
                k:alarm[k] for k in ("c","u","label","feature_q")}
            return None

        def control(self,i,q,state,last,out,row,event,forced=None):
            if event is not None or self.fired[i] or self.moves[i]:
                raise RuntimeError("Unexpected recovery")
            for r in row["active"]:
                if "normalized" not in r:
                    continue
                c,u=r["c"],r["u"]
                if c not in (0,2) or not 0 <= u < 23:
                    raise RuntimeError("Unexpected Actor slot")
                after=np.asarray(r["after_edge"])
                # Split the wrist and height corrections in timing58.stabilize
                # by reevaluating only the deterministic attitude operation.
                if u>=14:
                    after=attitude(after,self.parts[i][c].lock["angles"])
                r["wrist_replay"]=after.tolist()
                r["after_assist"]=out[:,7:].tolist()
                r["after_stabilize"]=next((x["before"] for x in row["adjust"]
                                           if x["c"]==c),r["after_assist"])
            return super().control(i,q,state,last,out,row,None)

    return FrozenA


class PolicyTap:
    """Record the physical pose request at the existing policy conversion API."""
    def __init__(self,policy):
        self.policy=policy
        self.sent=[]

    def build_model_input(self,*args,**kwargs):
        return self.policy.build_model_input(*args,**kwargs)

    def _response_to_action_chunk(self,request,*args,**kwargs):
        self.sent.append(np.concatenate([request["follow1_pos"],request["follow2_pos"]],axis=1))
        return self.policy._response_to_action_chunk(request,*args,**kwargs)


class StepTap:
    """Record the actual native action tensor immediately before env.step."""
    def __init__(self,env):
        self.env=env
        self.unwrapped=env.unwrapped
        self.native=[]

    def reset(self,*args,**kwargs):
        return self.env.reset(*args,**kwargs)

    def step(self,action):
        self.native.append(action.detach().clone())
        return self.env.step(action)


def run(env,policy,d,j,task):
    import torch
    import bench61,live61,run43
    # bench61 installs Worker60, which checks frozen weights and decoder hashes.
    # All patches are scoped to this invocation and restored on exceptions.
    sim,proxy=StepTap(env),PolicyTap(policy)
    # Child in run43 hardcodes /root as HOME. Scope this correction to its
    # subprocess binding so the existing inference process uses project caches.
    def worker(*args,**kwargs):
        kwargs["env"]=dict(kwargs["env"],HOME=os.environ["HOME"])
        return subprocess.Popen(*args,**kwargs)
    launch=SimpleNamespace(PIPE=subprocess.PIPE,Popen=worker)
    with patch.object(live61,"Live61",frozen_controller()), patch.object(run43,"subprocess",launch):
        bench61.run(sim,proxy,d,j,task)
    slots=len(j["seeds"])
    sent=np.stack(proxy.sent).reshape(-1,slots,5,14).transpose(0,2,1,3).reshape(-1,slots,14)
    native=torch.stack(sim.native).cpu().numpy()
    # bench58 reuses the actually executed prefix. Never simulate it twice.
    if j["mode"]=="sort":
        p=d.parent/j["anchor"]/"tx62.npz"
        if digest(p)!=j["tx_sha"]:
            raise RuntimeError("Changed transmission prefix")
        with np.load(p,allow_pickle=False) as prior:
            sent=np.concatenate((prior["command_sent"],sent))
            native=np.concatenate((prior["native_action"],native))
    steps=5*j["packets"]
    if sent.shape!=(steps,slots,14) or native.shape[:2]!=(steps,slots):
        raise RuntimeError((sent.shape,native.shape))
    if not (np.isfinite(sent).all() and np.isfinite(native).all()):
        raise RuntimeError("Nonfinite command")
    with (d/"tx62.npz").open("xb") as f:
        np.savez_compressed(f,command_sent=sent,native_action=native)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",nargs="?",default="v055a")
    print(prepare(Path.cwd(),parser.parse_args().tag)["batches"])
