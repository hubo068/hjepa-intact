"""Preassigned panels. Run from the project root; never overwrite a study."""
import sys, os, json, random, time, subprocess
from pathlib import Path
from study51 import digest, save
from study59 import capture

L, D = Path("logs"), Path("runs")
STEM = "v054d"
OLD = json.loads((L/"v054c_plan.json").read_text())["fresh"] if (L/"v054c_plan.json").is_file() else []
NEW = random.Random(604163).sample(range(56_000_000, 60_000_000), 40)
METHODS = ["off", "old", "fixed", "guard", "obs", "intact"]


def lane(g):
    return f"{STEM}_gpu{g}"


def name(g, k, mode="sort"):
    return f"{lane(g)}_{k:02d}_{mode}"


def spec(anchor, op, **params):
    assert (L/(anchor+".exit")).read_text().strip() == "0"
    folder = D/anchor
    data = json.loads((folder/"config.json").read_text())["job"]
    return dict(mode="sort", op=op, packets=118, extend=True, source="Full", sd=601,
                time="base", fix="both", edge=True, clearance=True, assist="steady",
                recover=False, fault=False, plus=True, seeds=data["seeds"], anchor=anchor,
                fork_sha=digest(folder/"fork.npz"), state_sha=digest(folder/"state.npz"), **params)


def publish(label, entries):
    path = L/(STEM+"_"+label+".json")
    jobs = [dict(name=name(g,k,j["mode"]), gpu=g, k=k, job=j) for g,k,j in entries]
    assert len({r["name"] for r in jobs}) == len(jobs)
    save(path, dict(time=time.ctime(), jobs=jobs,
         source={p.name:digest(p) for p in Path("src").glob("*60.*") if p.is_file()}))
    for g,k,j in entries:
        save(L/f"{lane(g)}_{k:02d}.json",j)


def setup():
    assert len(set(OLD+NEW)) == 80
    save(L/(STEM+"_design.json"), dict(train=OLD[:30], validation=OLD[30:], fresh=NEW,
        methods=METHODS, seed=601, model="Full", step_limit=590, clock=30, attempts=1,
        scope="Extended official sort_blocks, no blind robot data. Same prefix and slot.",
        primary="All 40 layouts, 3 stable placements with release and return. No simulator labels for control.",
        secondary="Original V054 strict evidence, native hits, protection counts and alignment at t21 <=1mm.",
        comparison="Intact minus off, old, fixed, guard, obs. Exact paired two-sided and Holm across the five. Bootstrap 20000 by layout.",
        alternatives=["continue","relift","regrab"], utility="p - .10 * steps/180"))
    publish("collect",[(g,k,spec(capture(g),"collect",split="train" if g<3 else "val",perturb=bool(k)))
                       for k in (0,1) for g in range(4)])
    publish("capture",[(g,2,dict(mode="capture",op="capture",seeds=NEW[10*g:10*g+10],packets=4)) for g in range(4)])


def launch(g):
    assert g in range(4)
    tag=lane(g)
    save(L/(tag+"_start.json"),dict(num=10,task="sort_blocks",time=time.ctime(),gpu=g))
    with (L/(tag+".launcher")).open("x") as log:
        subprocess.run(["bash","src/launch60.sh"],check=True,env=dict(os.environ,GPU43=str(g),RUN=tag),
                       stdout=log,stderr=subprocess.STDOUT)


if __name__=="__main__":
    if sys.argv[1]=="setup":setup()
    else:launch(int(sys.argv[1]))
