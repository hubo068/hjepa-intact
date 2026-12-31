"""V0.5.6 III. All allocations and hypotheses fixed before control suffixes are run."""
import os
import random
import sys
from protocol96 import p,ROOT,artifact,load,digest,run_many,receipts,contract as previous
from protocol96 import DEV as OLDDEV,PAIR as PRIOR,FIT as OLD,PREV as LEGACY

FORK,FIT,DEV,ROOTS,PAIR=("v056_fork100","v056_fit101","v056_dev102","v056_roots103","v056_pair104")
IDS={FORK:"branch100",FIT:"learn101",DEV:"trial102",ROOTS:"roots103",PAIR:"trial102"}
AUTH="logs/v056_third100_authorized.json"
SOURCES={PRIOR:"397378c4b3400ce41ec19cb5a3e7a80056ba277cf7d1750932e51e24c3372b7c",
         OLDDEV:"cdf6e9c53cae2804404cc7b869dd84973b175789f5ebeb647fb879c94e10709e",
         OLD:"f9c10fc4cde11eeda04007aa719391c945b372cff7f0b42725414faa5739c3af"}
SEEDS=(3072,3073,3074)
MAIN=("Stable","StableNoF","StableNoI","StableNone","C101","Split","I00","BC")
DEVGROUPS=("Swing","Axis","Shape","NoSwing","NoAxis","NoShape","Vis","Stable")
TESTS=tuple("Stable-"+g for g in MAIN[1:])
DEV_ANCHOR="v055c_dev_capture"
BOUNDS={FORK:1250,FIT:825,DEV:950,ROOTS:360,PAIR:7430}


def config():
    f=ROOT/AUTH
    assert f.is_file() and not f.is_symlink()
    assert load(f)==dict(study=FORK,hours=12,max_gpus=4,episodes=900)
    caps={r:t*(3 if r==ROOTS else 4) for r,t in BOUNDS.items()}
    assert sum(caps.values())<=12*3600
    layouts=random.Random(5610401).sample(range(110000000,115000000),30)
    assert len(layouts)*len(SEEDS)*len(MAIN)+100+10*len(DEVGROUPS)==900
    return dict(hours=12,gpus=4,episodes=900,allocation=caps,seeds=list(SEEDS),main=list(MAIN),
            tests=list(TESTS),dev=list(DEVGROUPS),layouts=layouts,sampling=5610401,old= SOURCES,
            principal="complete three-colour event, two-sided exact sign flips clustered by layout. Holm 7 at .05. No score-based retry, exclusion, model or metric change.",
            interpretation="Stable minus StableNoF tests Forward, minus StableNoI tests visual local inverse. Interaction descriptive. All 30 roots and all 3 seeds.",
            targets="Stable green pickup >=80%, yellow detection >=95%, red slip <=5%, red pickup >=85%. Describe interference, timing and safety. No stop on low performance.",
            development="100 matched prefix episodes then 80 developer episodes, no tuning. Old controls read only. RGB locator common to 8 main groups.",
            loss="C101 without weighting. Six independent movement ablations. Vis removes next proprioception from the local inverse target; Stable adds soft hold weights. Goal training and deployment keep the 3-packet prediction.",
            clock="measured Hand25 with fixed assignment, no retry, one 5x14 command per observation, same IK and safety")


def bounded(commands):
    name=os.environ["HJ_RUN_ID"]
    assert len(commands)==(3 if name==ROOTS else 4)
    assert config()["allocation"][name]==BOUNDS[name]*len(commands)
    run_many([["timeout","-k","5",str(BOUNDS[name]-5),*cmd] for cmd in commands])


def contract(run,files,costs,objective,**kw):
    for n,h in SOURCES.items():
        assert digest(ROOT/"runs/research"/n/"plan.json")==h
    files=list(files)+[AUTH,"src/protocol100.py"]+receipts(OLDDEV,"verify")+receipts(PRIOR,"verify")+receipts(OLD,"pilot","fit","verify")
    plan=previous(run,files,costs,objective,budget_policy=config(),**kw)
    plan["campaign"]["base_revision"]="48c02762783baff525d0928269b820797c25cb30"
    assert plan["budget"]["gpu_seconds"]==config()["allocation"][run]
    for t in plan["tasks"]:
        t["script"]="src/protocol100.py"
    return plan


def inputs(anchors):
    files=["cache/v055c/dino65.pt"]+["src/"+x for x in ("probe68.py","probe72.py","deploy68.py",
        "sensor65.py","audit93.py","audit66.py","score65.py","live93.py","live98.py","measure96.py",
        "assess67.py","bench58.py","closed65.py","schedule68.py","test_audit93.py","test_measure96.py")]
    for anchor in anchors:
        d="runs/"+anchor+"/"
        files.extend(d+f for f in ("state.npz","fork.npz","config.json","tx62.npz"))
        files.extend(d+f"{i}_{q:03}_{v}.jpg" for i in range(10) for q in range(5) for v in range(3))
        files.append("logs/"+anchor+".exit")
    return files


def execute_schedule(run,stage,tasks,launcher,replay):
    from baseline62 import save
    from schedule68 import finished
    out=ROOT/"runs"/run
    if stage=="evaluate":
        out.mkdir()
        save(out/"schedule.json",tasks)
        bounded([["bash","src/"+launcher,str(i),run] for i in range(4)])
        assert all(finished(j) for j in tasks)
        return dict(episodes=len(tasks)*10,schedule=digest(out/"schedule.json"))
    assert stage=="verify" and load(out/"schedule.json")==tasks
    data=replay(tasks)
    assert [b["job"] for b in data["records"]]==[j["run"] for j in tasks]
    for b,j in zip(data["records"],tasks):
        assert [r["seed"] for r in b["rows"]]==j["seeds"]
        assert all(r["total"]==7980 and r["task_edits"]==0 for r in b["rows"])
        assert b["selected"]==[1140,0] and max(b["first"].values())<1.e-6
    return data


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update(IDS)
    p.main(sys.argv[1:])
