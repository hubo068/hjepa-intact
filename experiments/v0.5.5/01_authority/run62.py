"""Run from the A10 project root after sourcing env.sh. Reserve a fourth card for A."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from fit62 import DEST,SEEDS,WARM,STEPS,PER_TASK,JOBS
from evaluate62 import CONTRASTS
import triplet62 as T

LOG=Path("logs")


def design():
    files=sorted([p for p in Path("src").glob("*62.py") if p.is_file()])
    return dict(jobs=[list(v) for v in JOBS],total_steps=WARM+STEPS,per_task=PER_TASK,
                data="Three real demonstration tasks, 48 train and 12 val roots per task. No test.",
                protocol="Mean 5-step two-hand xyz error (mm), paired by task and root. "
                         "Average seeds before stratified bootstrap. 5 sign tests with Holm.",
                warm="Common R2, no dynamics or inverse training, from random weights",
                mechanisms=CONTRASTS,source={p.name:T.sha(p) for p in files},
                split=T.sha(T.CACHE/"split.json"),original=T.sha(T.OLD))


def call(script,*args,gpu=None):
    env=os.environ.copy()
    if gpu is not None:env["CUDA_VISIBLE_DEVICES"]=str(gpu)
    print(time.ctime(),gpu,script,*args,flush=True)
    with (LOG/f"v055_real_{gpu}.log").open("a") as f:
        print(time.ctime(),script,*args,file=f,flush=True)
        subprocess.run([sys.executable,"-B",f"src/{script}.py",*map(str,args)],
                       env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def run(gpus):
    if len(set(gpus))!=len(gpus) or not 1<=len(gpus)<=3:raise ValueError(gpus)
    if any(i not in range(4) for i in gpus):raise ValueError(gpus)
    T.lock()
    protocol=LOG/"v055_real_plan.json"
    if not protocol.exists():
        with protocol.open("x") as f:json.dump(design(),f,indent=2)
    if T.read(protocol)!=json.loads(json.dumps(design())):raise RuntimeError("protocol changed")
    if not (T.CACHE/"check.json").exists():call("triplet62","check")
    print(T.read(T.CACHE/"check.json")["summary"],flush=True)
    with concurrent.futures.ThreadPoolExecutor(len(gpus)) as pool:
        if not (T.CACHE/"complete.json").exists():
            jobs=[pool.submit(call,"triplet62","dino","--rank",i,"--world",len(gpus),gpu=g)
                  for i,g in enumerate(gpus)]
            for job in jobs:job.result()
            call("triplet62","audit")
        call("windows62")
        def group_jobs(i):
            for g,s in JOBS:
                if g in ("I00","I01","I10","I11","bc"):
                    if SEEDS.index(s)%len(gpus)!=i:continue
                elif JOBS.index((g,s))%len(gpus)!=i:continue
                if not (DEST/f"{g}_{s}"/"result.json").is_file():
                    call("fit62",g,s,gpu=gpus[i])
        jobs=[pool.submit(group_jobs,i) for i in range(len(gpus))]
        for j in jobs:j.result()
    if not (DEST/"summary.json").exists():call("evaluate62")
    print("completed",time.ctime())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("gpus",nargs="+",type=int)
    run(parser.parse_args().gpus)
