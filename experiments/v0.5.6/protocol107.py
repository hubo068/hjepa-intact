"""V0.5.6 V. Goal training and controlled Hand25 attenuation. One authorization."""
import os
import random
import sys
from protocol96 import (p,ROOT,artifact,receipts,digest,load,contract as previous,run_many,
                        FIT as BASE,PREV)
FIT,DEV,ROOTS,PAIR="v056_fit107","v056_dev108","v056_roots108","v056_pair109"
IDS={FIT:"fit107",DEV:"trial108",ROOTS:"roots108",PAIR:"trial108"}
SEEDS=(3072,3073)
DG=("C101","G3","G4","G5","G6")
PG=("C101","G6","G6Half","G6Zero")
DT=("G3-C101","G4-G3","G5-G4","G6-G5")
PT=("G6-C101","G6Half-G6","G6Zero-G6Half","G6Zero-G6")
LIMITS={FIT:(4,1200),DEV:(4,1450),ROOTS:(2,400),PAIR:(4,2350)}
AUTH="logs/v056_goals107_authorized.json"
PRIOR={"v056_pair104":"74ce1b6b8bf1259dd5549765c8fdda3c60fc828fc3314b65d96ac61dd28b7104",
       "v056_goal105":"090e4872526248aa623b379c5ed3580c1aa03a9e3549660cec248b786cee3e6e",
       "v056_sweep106":"985379612b80957e370da078e8644ed2d960d4a2c36acdda18b5a43d9e09bc59",
       BASE:"f9c10fc4cde11eeda04007aa719391c945b372cff7f0b42725414faa5739c3af"}


def config():
    assert load(ROOT/AUTH)==dict(study=FIT,hours=6,episodes=260,max_gpus=4)
    caps={n:k*t for n,(k,t) in LIMITS.items()}
    assert sum(caps.values())<=6*3600
    meta=artifact(PREV,"pilot")["meta"]
    roots=random.Random(5610901).sample(range(115000000,120000000),20)
    dev=meta["dev_seeds"]
    assert len(dev)==10 and len(meta["train_seeds"])==34
    assert set(roots).isdisjoint(dev+meta["train_seeds"]+meta["excluded_train_seeds"])
    assert (len(DG)*len(dev)+len(PG)*len(roots))*len(SEEDS)==260
    return dict(hours=6,max_gpus=4,episodes=260,allocation=caps,seeds=list(SEEDS),
        dev=dev,layouts=roots,dev_groups=list(DG),main=list(PG),dev_tests=list(DT),tests=list(PT),
        seed=5610901,old=PRIOR,prior="bd99d09dddcd6d0e9432f63143ca1bd379162e3a",
        phases="Fit eight final H0 adapters once. Develop on 10 old roots then fixed 20 new roots. Keep C101 as authorized anchor. No score-based selection, resampling or retry.",
        primary="Three-colour physical event incl stable placement and home. Per-layout mean over two seeds, exact two-sided sign flips, Holm .05 within each 4-test family. Development exploratory only. Positive delta and adjusted p<.05 for superiority. No equivalence claim.",
        diagnostics="Compare same-actor predicted vs copied or shuffled goals, coordinate response, 5x14 outputs, physical pickup, latency and safety edits. Omitted: blind, transfer, online Forward, recovery.",
        reference="Hand25 feedback. Primary ladder reuses the exact G6 checkpoints and scales only the fitted component 25%, 12.5%, 0%. Measured XYZ, previously issued rotation and jaw remain. Same fixed task clock and common causal locator throughout.")


def contract(run,files,costs,objective,**kw):
    for n,h in PRIOR.items():
        assert digest(ROOT/"runs/research"/n/"plan.json")==h
    paths=list(files)+[AUTH,"src/protocol107.py"]+receipts(BASE,"fit","verify")+receipts(PREV,"pilot")
    paths+=[f"weights/{BASE}/C101_{s}.pt" for s in SEEDS]
    paths+=["runs/research/"+n+"/plan.json" for n in PRIOR]
    cfg=config()
    plan=previous(run,paths,costs,objective,budget_policy=cfg,**kw)
    assert plan["budget"]["gpu_seconds"]==cfg["allocation"][run]
    for t in plan["tasks"]:t["script"]="src/protocol107.py"
    return plan


def bounded(cmds):
    n,wall=LIMITS[os.environ["HJ_RUN_ID"]]
    assert len(cmds)==n
    run_many([["timeout","-k","5",str(wall-5),*c] for c in cmds])


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update(IDS)
    p.main(sys.argv[1:])
