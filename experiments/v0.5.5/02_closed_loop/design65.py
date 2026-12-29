"""Immutable Isaac demonstration and paired evaluation split, V0.5.5 supplement."""
import json
from pathlib import Path
import random
from unittest.mock import patch
from zipfile import ZipFile, ZIP_STORED
import baseline62 as base

DRAW = 650612
TAGS = [f"train{i:02d}" for i in range(7)] + ["dev", "screen0", "screen1"]
SEEDS = random.Random(DRAW).sample(range(72_000_000, 78_000_000), 10*len(TAGS))
PROJECT = Path(__file__).resolve().parent.parent
LOCK = PROJECT/"logs/v055c_design.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def plan():
    protocol = base.protocol(PROJECT,"v055a")
    del protocol["batches"], protocol["run"]
    protocol.update(draw=DRAW, seeds={key: SEEDS[10*i:10*i+10] for i,key in enumerate(TAGS)},
                    additions={f:base.digest(PROJECT/"src"/f) for f in
                               ["launch65.sh","probe65.py","design65.py"]},
                    policy="Full_601 and inherited clearance, no retries",
                    train="train00..06 only; dev for tuning; screen0,1 unopened for training",
                    sensors="front,left,right at 6 Hz; wrist state, sent and native action at 30 Hz")
    return protocol


def check():
    assert read(LOCK) == plan()


def schedule(rank):
    if rank not in range(4):
        raise ValueError(rank)
    # Allocate each root to exactly one rank. Only capture unseen screen starts.
    for ix in [rank,rank+4,rank+8]:
        if ix >= len(TAGS):
            continue
        key = TAGS[ix]
        for mode in (["capture"] if key.startswith("screen") else ["capture","sort"]):
            yield "v055c_"+key, mode, read(LOCK)["seeds"][key]


def collect(env, policy, folder, job, task):
    if job["mode"] == "capture":
        return base.run(env,policy,folder,job,task)
    import bench58
    origin = bench58.sense
    seen = [5]*len(job["seeds"])
    with ZipFile(folder/"views65.zip","x",compression=ZIP_STORED,allowZip64=True) as views:
        def capture(obs,policy,i):
            item = origin(obs,policy,i)
            for k,buf in enumerate(item[-1]):
                views.writestr(f"{i}_{seen[i]:03}_{k}.jpg",buf)
            seen[i] += 1
            return item
        with patch.object(bench58,"sense",capture):
            base.run(env,policy,folder,job,task)
    assert seen == [119]*len(seen)


if __name__=="__main__":
    base.save(LOCK,plan())
    check()
    print(list(read(LOCK)["seeds"]))
