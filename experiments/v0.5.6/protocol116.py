"""Round VII scope. Do not charge legacy runs or use device 3."""
import os,sys,random
from protocol96 import (p,ROOT,run_many,load,digest,receipts,artifact,contract as previous,
                        FIT as BASE, PREV)
from stats118 import DEVGROUPS as DG,MAIN as PG,DEVTESTS as DT,TESTS as PT,SEEDS,NEARTESTS,DEVNEARTESTS,REFERENCE
from protocol112 import FIT as OLD,G6,DEV_ANCHOR,PRIOR as HISTORICAL

FIT,DEV,ROOTS,PAIR="v056_fit116","v056_dev117","v056_roots117","v056_pair118"
IDS={FIT:"fit116",DEV:"trial117",ROOTS:"roots117",PAIR:"trial117"}
AUTH="logs/v056_feedback116_authorized.json"
PRIOR={**HISTORICAL,OLD:"b5f548c358eb662ef0028bc59543a1ba08b70d871c821a0a23c57be397306d9f",
       "v056_pair114":"0e9949a5c49c576ea49917b4913328880b6aefa5392f1d20acc7517f5bc8d6ba",
       "v056_dev113":"517fda3e6201a34acf4232b511d0e3a7d7265c49d105534ebbae073a29bc9294"}
# Each tier is a hard cap. No default selects a tier or starts a run.
TIERS={520:(8,10,1200,2900,5200),840:(12,20,1400,3000,9400),1160:(16,30,1500,3000,14000)}


def scope():
    approval=load(ROOT/AUTH)
    n=approval["episodes"]
    h,count,fit,dev,pair=TIERS[n]
    assert approval==dict(study=FIT,hours=h,max_gpus=3,episodes=n,withheld=[3])
    return h,n,count,{FIT:(3,fit),DEV:(3,dev),ROOTS:(count//10,480),PAIR:(3,pair)}


def config():
    HOURS,EPISODES,COUNT,LIMITS=scope()
    caps={k:n*t for k,(n,t) in LIMITS.items()}
    assert sum(caps.values())<=HOURS*3600
    meta=artifact(PREV,"pilot")["meta"]
    dev=artifact("v056_anchor89","verify")["roots"][:10]
    roots=random.Random(5611801).sample(range(130000000,135000000),COUNT)
    old=sum((artifact(k,"verify")["statistics"]["seeds"] for k in ("v056_pair109","v056_pair114")),[])
    assert len(set(dev+roots))==10+COUNT and len(meta["train_seeds"])==34
    assert set(roots+dev).isdisjoint(old+meta["dev_seeds"]+meta["train_seeds"]+meta["excluded_train_seeds"])
    assert (len(DG)*len(dev)+len(PG)*len(roots))*len(SEEDS)==EPISODES
    return dict(hours=HOURS,max_gpus=3,withheld=[3],episodes=EPISODES,allocation=caps,seeds=list(SEEDS),
        layouts=roots,dev=dev,dev_groups=list(DG),main=list(PG),dev_tests=list(DT),tests=list(PT),
        near_tests=list(NEARTESTS),dev_near_tests=list(DEVNEARTESTS),alpha=REFERENCE,seed=5611801,old=PRIOR,
        prior="0126d8306b7e617a7193cc31af759a9becf39f20",
        phases="Preserve four anchors. No selection. 200 pilot, then all independent paired rollouts. No retry.",
        exploratory="All 200 exploratory trials. Exact layout sign swaps, Holm within six event tests and within three risk tests. No policy selection.",
        primary="All episodes. Three physical transfers, release, placement and home. Root-level seed mean. Two-sided exact sign swaps. Holm .05 over 12 comparisons. Positive corrected effect required. Interaction descriptive.",
        safety="Separate 4-test risk family. Any measured TCP gap <105 mm in 590 steps. Negative favorable. Not contact.",
        limitations="Fixed assignment. Clock predicts phase and skill within assignment only. No recovery, real or transfer inference.")


def contract(run,files,costs,objective,**kw):
    for k,h in PRIOR.items():assert digest(ROOT/"runs/research"/k/"plan.json")==h
    paths=list(files)+[AUTH,"src/protocol116.py","src/stats118.py"]+receipts(BASE,"fit","verify")
    paths+=receipts(G6,"fit","verify")+receipts(PREV,"pilot","fit")
    paths+=receipts(OLD,"fit","verify")+receipts("v056_anchor89","verify")
    for k in ("v056_pair109","v056_pair114","v056_dev113"):paths+=receipts(k,"verify")
    paths+=[f"weights/{src}/{g}_{s}.pt" for src,g in ((BASE,"C101"),(G6,"G6"),(OLD,"R12"),(OLD,"T12")) for s in SEEDS]
    cfg=config()
    plan=previous(run,paths,costs,objective,budget_policy=cfg,**kw)
    assert plan["budget"]["gpu_seconds"]==cfg["allocation"][run]
    for t in plan["tasks"]:t["script"]="src/protocol116.py"
    return plan


def bounded(cmds):
    n,wall=scope()[3][os.environ["HJ_RUN_ID"]]
    assert len(cmds)==n and n<=3
    run_many([["timeout","-k","5",str(wall-5),*c] for c in cmds])


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update(IDS)
    p.main(sys.argv[1:])
