"""VIII and V06. Preregistered, non-transferable job ceilings and disjoint evaluations."""
import os,sys,random
from protocol96 import (p,ROOT,load,digest,run_many,receipts,artifact,contract as previous,PREV, FIT as BASE)
from protocol112 import G6,DEV_ANCHOR
SCENE,FIT,DEV,ROOTS,PAIR,HIGH,HDEV,HPAIR,MT,MDEV,MPAIR=["v056_scene121","v056_fit122","v056_dev123","v056_roots123","v056_pair124","v06_fit127","v06_dev127","v06_pair127","v06_mt128","v06_mtdev128","v06_mtpair128"]
IDS=dict(zip((SCENE,FIT,DEV,ROOTS,PAIR,HIGH,HDEV,HPAIR,MT,MDEV,MPAIR),
    ("scene121","fitdyn122","trial123","roots123","trial123","learn126","trial123","trial123","learn126","trialmt128","trialmt128")))
AUTH="logs/v056_eighth121_authorized.json"
SEEDS=(3072,3073)
LIMITS={SCENE:(0,0),FIT:(3,1200),DEV:(3,1800),ROOTS:(2,480),HIGH:(2,900),HDEV:(3,1200),MT:(1,1800),MDEV:(3,900),
        PAIR:(3,5350),HPAIR:(3,3500),MPAIR:(3,2000)}
COUNT={DEV:80,PAIR:320,HDEV:40,HPAIR:160,MDEV:30,MPAIR:120}
LOW=("BC","I00","I10","I01","I11")
PG=(*LOW,"Direct","R12","Robust")
DG=(*LOW,"Direct","R12","Repeat")
HG=("A","B","C","D")
LOWTEST=("I10-I00","I11-I01","I01-I00","I11-I10","I11-I00","I11-BC","I11-I10-I01+I00")
HIGHTEST=("D-C","D-B","B-A","C-A","D-B-C+A")
HISTORY="v056_pair118"
LAST="v056_fit116"
OLD="v056_fit112"
def scope():
    assert load(ROOT/AUTH)=={"study":"v056_scene121","hours":16,"max_gpus":3,"withheld":[3],"episodes":750,"pilot":[80,40,30],"formal":[320,160,120]}
    return 16,750,20,LIMITS

def config():
    scope()
    caps={k:n*t for k,(n,t) in LIMITS.items()}
    assert sum(caps[k] for k in (PAIR,HPAIR,MPAIR))<=36000 and sum(caps[k] for k in caps if k not in (PAIR,HPAIR,MPAIR))<=21600
    assert sum(COUNT.values())==750
    dev=artifact("v056_anchor89","verify")["roots"][:10]
    roots=random.Random(5612401).sample(range(145000000,150000000),20)
    meta=artifact(PREV,"pilot")["meta"]
    assert len(set(dev+roots))==30 and len(meta["train_seeds"])==34
    assert set(roots+dev).isdisjoint(meta["train_seeds"]+meta["excluded_train_seeds"]+meta["dev_seeds"])
    assert set(roots+dev).isdisjoint(artifact(HISTORY,"verify")["statistics"]["seeds"])
    return dict(hours=16,episodes=750,max_gpus=3,withheld=[3],allocation=caps,seeds=list(SEEDS),dev=dev,layouts=roots,
        assigned=COUNT,draw=5612401,formal=list(PG),pilot=list(DG),high=list(HG),low_tests=list(LOWTEST),high_tests=list(HIGHTEST),
        criterion="Physical transfer + released stable placement of all three + withdrawal. 20 roots, two seed repeats per root. No exclusions. Two-sided exact root flips, 20000 bootstrap resamples and Holm .05 within low (7) and planning (5) families. No pooling across tasks.",
        limitations="Fixed dispatch. No multi-packet Forward rollout. Prefix reuse subject to observed agreement. Task-specific native predicates only for MT. No blind access, no robot.")
def contract(run,files,costs,objective,**kw):
    assert digest(ROOT/"runs/research"/HISTORY/"plan.json")=="0ddad19f07757d561f46351e314f7c864d7010aee4235e95c3986fa503077454"
    paths=list(files)+[AUTH,"src/protocol121.py"]+receipts(HISTORY,"verify")+receipts("v056_anchor89","verify")
    cfg=config()
    plan=previous(run,paths,costs,objective,budget_policy=cfg,**kw)
    assert plan["budget"].get("gpu_seconds",0)==cfg["allocation"][run]
    assert plan["budget"].get("episodes",0)==COUNT.get(run,0)
    for t in plan["tasks"]:t["script"]="src/protocol121.py"
    return plan
def bounded(cmds):
    n,wall=LIMITS[os.environ["HJ_RUN_ID"]]
    assert len(cmds)==n and 0<n<=3
    run_many([["timeout","-k","5",str(wall-5),*c] for c in cmds])
def active():
    return os.environ["HJ_RUN_ID"] if "HJ_TASK_ID" in os.environ else sys.argv[2]
if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update(IDS)
    p.main(sys.argv[1:])
