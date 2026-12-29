"""Stage 2, bound to the original execution path. No recovery or hidden labels."""
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

from baseline62 import digest, job as spec, save
from design65 import read, PROJECT, SEEDS
import plan66

PLAN = PROJECT/"logs/v055e_plan.json"
ROOT = PROJECT/"runs"
GROUPS = ("Affine","BC","I11","Split")
SOURCE = ("margin67.py","branch67.py","launch67.sh","assess67.py")
DRAW = 672817


def plan():
    fit = ROOT/"v055e_margin/fit.json"
    assert read(fit)["code"] == digest(PROJECT/"src/margin67.py")
    fresh = random.Random(DRAW).sample(range(78_000_000,81_000_000),20)
    assert not set(SEEDS).intersection(fresh)
    return dict(draw=DRAW,fresh=fresh,base=digest(plan66.PLAN),fit=digest(fit),
                code={k:digest(PROJECT/"src"/k) for k in SOURCE},
                checks="screen0+1: previously seen 20, one seed, Affine BC I11 Split paired with originals",
                followup="new 20: one seed, BC and Split each before/after; descriptive, no pooling",
                observations="elbow near or below -2.782 during lift/carry, dip, slip, continuous task",
                groups=list(GROUPS),seed=651)


def capture(rank):
    i = rank//2
    ids = read(PLAN)["fresh"][10*i:10*i+10]
    run = f"v055e_new{i}_capture"
    return dict(spec(PROJECT,run,ids,"capture"),run=run)


def finished(job):
    if job["mode"] != "capture":
        return plan66.done(job)
    name = job["run"]
    status = PROJECT/"logs"/(name+".exit")
    if not status.exists() or not status.stat().st_size:
        return False
    assert status.read_text().strip()=="0"
    assert read(ROOT/name/"config.json")["job"] == job
    return (ROOT/name/"tx62.npz").exists()


def panel(rank):
    assert 0 <= rank < 4 and plan()==read(PLAN)
    c = capture(rank)
    if rank%2 == 0:
        yield c
    cfg = read(ROOT/"v055e_margin/fit.json")["weights"]
    source = read(plan66.PLAN)["batches"]
    def run(name, mode, group, alt):
        j = next(x for x in source if x["panel"]==mode and x["key"]==group+"_651")
        if alt:
            j = dict(j,key=cfg[group]["key"],weights=cfg[group]["new"])
        assert digest(PROJECT/"weights/v055c"/(j["key"]+".pt"))==j["weights"]
        return dict(j,run=name,adjusted=alt)
    group = GROUPS[rank]
    for p in ("screen0","screen1"):
        yield run(f"v055e_again_{group}_{p}",p,group,True)
    for _ in range(120):
        if finished(c):
            break
        time.sleep(5)
    assert finished(c)
    d = ROOT/c["run"]
    for i, group in enumerate(("BC","Split")):
        alt = bool((rank+i+rank//2)%2)
        p = f"new{rank//2}"
        name = f"v055e_{p}_{group}_{int(alt)}"
        j = run(name,"screen0",group,alt)
        yield dict(j,panel=p,anchor=c["run"],seeds=c["seeds"],fork_sha=digest(d/"fork.npz"),
                   state_sha=digest(d/"state.npz"),tx_sha=digest(d/"tx62.npz"))


def main():
    import probe66
    # Import closed65 after Kit starts up, as in the main screen.
    real = probe66.AppLauncher
    original_done = plan66.done

    class Launcher(real):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            import closed65
            from baseline62 import run
            native = closed65.execute
            def execute(env,policy,d,j,task,dino):
                if j["mode"]=="capture":
                    return run(env,policy,d,j,task)
                return native(env,policy,d,j,task,dino)
            closed65.execute = execute

    with patch.object(probe66,"AppLauncher",Launcher),patch.object(plan66,"panel",panel), \
         patch.object(plan66,"done",lambda j:finished(j) if j["mode"]=="capture" else original_done(j)):
        probe66.main()


if __name__=="__main__":
    if sys.argv[1]=="lock":
        save(PLAN,plan())
    elif sys.argv[1]=="check":
        assert all(finished(j) for j in panel(int(sys.argv[2])))
    else:
        main()
