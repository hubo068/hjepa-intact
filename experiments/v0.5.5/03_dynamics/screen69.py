"""Fresh screen. Each rank rotates over all panels; training seeds never add roots."""
import random
import sys

from baseline62 import digest,save
from design65 import PROJECT,read
import schedule68 as S
from stats68 import GROUPS,TRAINING
from train69 import PLAN as TRAIN,OUT,design

PLAN=S.LOG/"v055g_screen.json"
DRAW=691235


def protocol():
    assert design()==read(TRAIN) and read(S.LOCK)==S.protocol()
    record=read(OUT/"summary.json")
    jobs=[]
    for g in (*GROUPS,"Clean"):
        for seed in TRAINING:
            key=f"{g}_{seed}"
            if key not in record:
                assert g=="Clean" and seed!=681
                continue
            r=record[key]
            assert r["sha"]==digest(PROJECT/"weights/v055g"/(key+".pt"))
            for i,anchor in enumerate(S.STATES):
                job=S.sort(anchor,f"v055g_{key}_fresh{i}",g,seed,r["sha"],key,"v055g",f"fresh{i}")
                assert job["seeds"]==read(S.LOCK)["ranks"][i][-1]["seeds"]
                jobs.append(dict(job,variant=r["variant"]))
    assert len(jobs)==100
    random.Random(DRAW).shuffle(jobs)
    return dict(jobs=jobs,draw=DRAW,train=digest(TRAIN),summary=digest(OUT/"summary.json"),
                primary="bridge, 40 layouts x 4 seeds x 6 groups",
                auxiliary="Clean versus Split seed 681, 40 paired layouts")


def trial(stage,rank):
    assert stage=="main" and 0<=rank<4
    p=read(PLAN)
    assert digest(TRAIN)==p["train"]
    return p["jobs"][rank::4]


if __name__=="__main__":
    if sys.argv[1]=="lock":
        save(PLAN,protocol())
    else:
        assert read(PLAN)==protocol()
