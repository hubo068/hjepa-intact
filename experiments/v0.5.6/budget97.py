"""Explicit per-study caps. A missing second-round authorization blocks all GPU work."""
import os
import random
from protocol96 import FIT,ROOTS,DEV,PAIR,ROOT,SEEDS,load,run_many
from stats96 import CUBE,MAIN,TESTS

AUTH="logs/v056_second96_authorized.json"


def settings(hours,episodes):
    assert (hours,episodes) in ((12,600),(8,400))
    n=30 if episodes==600 else 20
    groups=list(CUBE)+(["Full"] if n==30 else list(MAIN[:4]))
    train=list(SEEDS if n==30 else SEEDS[:1])
    new=random.Random(569801).sample(range(105000000,108000000),n)
    times=({FIT:1200,DEV:2600,ROOTS:600,PAIR:6000} if n==30 else
           {FIT:960,DEV:1750,ROOTS:600,PAIR:4000})
    allocation={k:(n//10 if k==ROOTS else 4)*t for k,t in times.items()}
    assert sum(allocation.values())<=hours*3600
    assert 10*len(groups)*len(train)+n*len(MAIN)*len(SEEDS)==episodes
    return dict(gpu_hours=hours,episodes=episodes,gpus=4,allocation=allocation,
                dev_groups=groups,dev_seeds=train,layouts=new,main=list(MAIN),
                seeds=list(SEEDS),tests=list(TESTS),selection=569801,
                primary="event, positive contrast at two-sided Holm p<.05 in the six prespecified tests",
                engineering="Full red pickup >=70%, median closure XY <=15 mm, abs median signed height <=10 mm, median crossing within 5 steps of Split. Report partial progress.",
                selection_policy="Full fixed before development. Never retune or stop on score. No failure resampling.")


def scope():
    file=ROOT/AUTH
    if not file.is_file() or file.is_symlink():
        raise RuntimeError("No second-round GPU budget supplied")
    approval=load(file)
    assert approval["study"]==FIT and approval["max_gpus"]==4
    return settings(approval["gpu_hours"],approval["episodes"])


def bounded(commands):
    run=os.environ["HJ_RUN_ID"]
    s=scope()
    assert len(commands)==(len(s["layouts"])//10 if run==ROOTS else 4)
    seconds=s["allocation"][run]//len(commands)
    run_many([["timeout","-k","5",str(seconds-5),*cmd] for cmd in commands])
