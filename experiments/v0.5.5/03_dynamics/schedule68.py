"""Lock the pilot, interventions and fresh initial states before screening."""
from pathlib import Path
import random
import sys
import numpy as np

from design65 import read, PROJECT, SEEDS, TAGS, check
from baseline62 import job, save, digest

ROOT=PROJECT/"runs"
LOG=PROJECT/"logs"
PILOT=ROOT/"v055f_pilot"
LOCK=LOG/"v055f_design.json"
STATES=tuple("v055f_hold%d_capture"%i for i in range(4))
DRAW=681231
SOURCE=("schedule68.py","probe68.py","deploy68.py","launch68.sh","control68.py",
        "closed65.py","sensor65.py","score65.py","audit66.py","pick51.py","bench58.py",
        "probe66.py","design65.py","baseline62.py")
SCENES=("offset+","offset-","low","soft","weak","offset-","offset+","low","soft","weak")


def checkpt(j):
    return PROJECT/"weights"/j["dir"]/(j["key"]+".pt")


def sort(anchor,name,policy,seed,weights,key,directory,panel):
    d=ROOT/anchor
    cfg=read(d/"config.json")
    assert cfg["job"]["mode"]=="capture" and (LOG/(anchor+".exit")).read_text().strip()=="0"
    return dict(mode="sort",packets=118,extend=True,task="sort_blocks",policy=policy,training=seed,
                anchor=anchor,run=name,panel=panel,seeds=cfg["job"]["seeds"],weights=weights,
                key=key,dir=directory,recovery=False,fork_sha=digest(d/"fork.npz"),
                state_sha=digest(d/"state.npz"),tx_sha=digest(d/"tx62.npz"))


def rollout(rank):
    # Same randomized development roots as the original teaching policy.
    metrics=read(PILOT/"summary.json")
    names=list(metrics)
    assert len(names)==12
    for k in names[rank::4]:
        yield sort("v055c_dev_capture","v055f_pilot_"+k,k,681,metrics[k]["sha"],k,"v055f","dev")
    for ix in (rank,rank+4):
        tag=TAGS[ix]
        assert tag.startswith("train") or tag=="dev"
        anchor="v055c_"+tag
        seeds=read(ROOT/(anchor+"_capture")/"config.json")["job"]["seeds"]
        setup=job(PROJECT,anchor,seeds,"sort")
        challenge=[[(10*ix+i)%3,SCENES[(i+ix)%10]] for i in range(10)]
        yield dict(setup,challenge=challenge,panel=tag,run="v055f_fix_"+tag)
    seeds=random.Random(DRAW).sample(range(81_000_000,87_000_000),40)
    assert not set(seeds).intersection(SEEDS)
    yield dict(job(PROJECT,"",seeds[rank*10:rank*10+10],"capture"),run=STATES[rank])


def protocol():
    check()
    return dict(source={k:digest(PROJECT/"src"/k) for k in SOURCE},draw=DRAW,
                pilot=digest(PILOT/"summary.json"),base=digest(LOG/"v055f_pilot.json"),
                ranks=[list(rollout(i)) for i in range(4)],note="dev decisions only; fresh anchors sealed")


def finished(j):
    p=LOG/(j["run"]+".exit")
    if not p.exists() or p.stat().st_size==0:return False
    assert p.read_text().strip()=="0" and read(ROOT/j["run"]/"config.json")["job"]==j
    return (ROOT/j["run"]/("tx62.npz" if "op" in j else "deployed.npz")).exists()


def panel(stage,rank):
    if stage=="pilot":
        assert protocol()==read(LOCK)
        return read(LOCK)["ranks"][rank]
    from screen69 import trial
    return trial(stage,rank)


def modify(cmd,u,case):
    """Physics challenges at the command interface, no feedback spoofing."""
    if case in ("offset+","offset-") and 6<=u<=8:
        cmd[:,1]+=(1 if case=="offset+" else -1)*(.006,.012,.012)[u-6]
    elif case=="low" and 18<=u<=20:
        cmd[:,2]-=(.012,.024,.032)[u-18]
    elif case in ("soft","weak") and 18<=u<=20:
        cmd[:,6]=2.52 if case=="soft" else 3.06


if __name__=="__main__":
    if sys.argv[1]=="lock":
        save(LOCK,protocol())
    elif sys.argv[1]=="check":
        assert all(finished(j) for j in panel(sys.argv[2],int(sys.argv[3])))
    else:raise ValueError(sys.argv[1])
