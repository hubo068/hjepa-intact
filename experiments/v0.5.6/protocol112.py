"""V0.5.6 VI: same frozen G6 actor, matched residual heads. No device 3."""
import os,sys,random
from protocol96 import (p,ROOT,run_many,load,digest,receipts,artifact,contract as previous,
                        FIT as BASE, PREV)
from stats114 import DEVGROUPS as DG,MAIN as PG,DEVTESTS as DT,TESTS as PT,SEEDS,NEARTESTS,REFERENCE

FIT,DEV,ROOTS,PAIR="v056_fit112","v056_dev113","v056_roots113","v056_pair114"
IDS={FIT:"fit112",DEV:"trial113",ROOTS:"roots113",PAIR:"trial113"}
G6="v056_fit107"
DEV_ANCHOR="v056_anchor89_00_capture"
AUTH="logs/v056_relative112_authorized.json"
LIMITS={FIT:(3,1200),DEV:(3,3300),ROOTS:(2,480),PAIR:(3,4500)}
PRIOR={G6:"6897a7367d49a5f656fe06b2a7287059538f260e56b9bd893a192f224c02b603",
       "v056_pair109":"65ebee375d4b13c8c3bde294e109b46cf4a0352041c45cc0a2958672c0575ac2",
       "v056_anchor89":"4e6ced3e85e49feae9238d7bef0407ad821e4234b8cce22279edaedab905a061",
       BASE:"f9c10fc4cde11eeda04007aa719391c945b372cff7f0b42725414faa5739c3af"}


def config():
    assert load(ROOT/AUTH)==dict(study=FIT,hours=8,max_gpus=3,episodes=560,withheld=[3])
    caps={k:n*t for k,(n,t) in LIMITS.items()}
    assert sum(caps.values())<=8*3600
    meta=artifact(PREV,"pilot")["meta"]
    dev=artifact("v056_anchor89","verify")["roots"][:10]
    roots=random.Random(5611401).sample(range(120000000,125000000),20)
    old=artifact("v056_pair109","verify")["statistics"]["seeds"]
    assert len(set(dev+roots))==30 and len(meta["train_seeds"])==34
    assert set(roots+dev).isdisjoint(old+meta["dev_seeds"]+meta["train_seeds"]+meta["excluded_train_seeds"])
    assert (len(DG)*len(dev)+len(PG)*len(roots))*len(SEEDS)==560
    return dict(hours=8,max_gpus=3,withheld=[3],episodes=560,allocation=caps,seeds=list(SEEDS),
        layouts=roots,dev=dev,dev_groups=list(DG),main=list(PG),dev_tests=list(DT),tests=list(PT),
        near_tests=list(NEARTESTS),alpha=REFERENCE,seed=5611401,old=PRIOR,
        prior="ce13f65084dc8bbb036863e9abc7aa9d965f2cb0",
        phases="One fit per head and seed. 240 developer regressions on old unseen-by-these-weights anchors. 320 new paired episodes, no selection, replacement or retries.",
        primary="All episodes. Three physical transfers, terminal positions, release, home. Within root average over both training seeds. Exact two-sided sign swaps, Holm .05 within 7 primary comparisons. Positive corrected significant effect required for improvement. No equivalence claim.",
        safety="Secondary separate 4-test Holm family. Any measured TCP separation <105mm in the 590 steps. Negative favorable. No claim of contact or safety certification.",
        limitations="Fixed allocation and time tokens. Frozen G6 and C101. Same safety, no recovery. No dynamics, real, blind or transfer inference.")


def contract(run,files,costs,objective,**kw):
    for k,h in PRIOR.items():assert digest(ROOT/"runs/research"/k/"plan.json")==h
    paths=list(files)+[AUTH,"src/protocol112.py","src/stats114.py"]+receipts(BASE,"fit","verify")
    paths+=receipts(G6,"fit","verify")+receipts(PREV,"pilot")
    paths+=receipts("v056_pair109","verify")+receipts("v056_anchor89","verify")
    paths += [f"weights/{source}/{prefix}_{s}.pt" for source,prefix in ((BASE,"C101"),(G6,"G6")) for s in SEEDS]
    cfg=config()
    plan=previous(run,paths,costs,objective,budget_policy=cfg,**kw)
    assert plan["budget"]["gpu_seconds"]==cfg["allocation"][run]
    for t in plan["tasks"]:t["script"]="src/protocol112.py"
    return plan


def bounded(cmds):
    n,wall=LIMITS[os.environ["HJ_RUN_ID"]]
    assert len(cmds)==n and n<=3
    run_many([["timeout","-k","5",str(wall-5),*c] for c in cmds])


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update(IDS)
    p.main(sys.argv[1:])
