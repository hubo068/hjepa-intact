"""Fixed screen, repeated seeds are NOT extra layouts. No teacher on the policy path."""
import os
import sys
from pathlib import Path
import json
import random
from baseline62 import digest,save
from design65 import LOCK,PROJECT,read,check

PLAN=PROJECT/"logs/v055d_screen.json"


def specs():
    check()
    root=PROJECT
    train=read(root/"logs/v055c_fit.json")
    assert all(digest(root/"src"/f)==h for f,h in train["source"].items())
    assert digest(root/"cache/v055c/dino65.pt")==train["dino"]
    batches=[]
    for t in train["seeds"]:
        for group in train["groups"]:
            if t!=train["seeds"][0] and group in ("Affine","Direct","NoGoal"):
                continue
            key=f"{group}_{t}"
            result=read(root/"runs/v055c_models"/key/"result.json")
            weight=result["model"]
            assert result["plan"]==digest(root/"logs/v055c_fit.json")
            assert weight==digest(root/"weights/v055c"/(key+".pt"))
            for k in ("screen0","screen1"):
                name=f"v055d_{key}_{k}"
                anchor="v055c_"+k+"_capture"
                src=root/"runs"/anchor
                assert (root/"logs"/(anchor+".exit")).read_text().strip()=="0"
                seeds=read(LOCK)["seeds"][k]
                assert read(src/"config.json")["job"]["seeds"]==seeds
                batches.append(dict(mode="sort",packets=118,extend=True,task="sort_blocks",weights=weight,
                        policy=group,key=key,training=t,panel=k,seeds=seeds,anchor=anchor,run=name,
                        fork_sha=digest(src/"fork.npz"),state_sha=digest(src/"state.npz"),
                        tx_sha=digest(src/"tx62.npz"),recovery=False))
    assert len(batches)==48
    random.Random(66136).shuffle(batches)
    return dict(batches=batches,train=digest(root/"logs/v055c_fit.json"),tests=train["tests"],
                dino=train["dino"],sources={f:digest(root/"src"/f) for f in
                 ("closed65.py","isolate65.py","probe66.py","plan66.py","launch66.sh","audit66.py",
                  "pairs65.py","bench58.py","pick51.py","baseline62.py","interface57.py")},
                endpoint="bridge equals project final AND fixed-window evidence AND uninterrupted +/-15",
                other="event,native,passed,strict descriptive. Affine, Direct, NoGoal only on seed 651.")


def panel(rank):
    assert rank in range(4)
    p=read(PLAN)
    return p["batches"][rank::4]


def done(job):
    name=job["run"]
    p=PROJECT/"logs"/(name+".exit")
    if not p.exists():return False
    assert p.read_text().strip()=="0"
    assert read(PROJECT/"runs"/name/"config.json")["job"]==job
    return (PROJECT/"runs"/name/"deployed.npz").exists()


if __name__=="__main__":
    if sys.argv[1]=="lock":
        save(PLAN,specs())
        print(digest(PLAN))
    elif sys.argv[1]=="check":
        assert specs()==read(PLAN)
    elif sys.argv[1]=="finished":
        assert all(done(j) for j in panel(int(sys.argv[2])))
    else:
        raise ValueError(sys.argv[1])
