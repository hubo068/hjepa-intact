"""V0.5.6 supplement II. Independent CPU recovery of earlier developer predictions."""
import os
import sys
import time
from pathlib import Path
import protocol81 as p
from protocol81 import ROOT,load,digest,run_many
from protocol90 import check90,AUTHOR,FILES,COMMIT,artifact

PREV="v056_fit92"
PRIOR="v056_pair93"
REPLAY="v056_replay96"
FIT="v056_fit97"
DEV="v056_dev98"
ROOTS="v056_roots98"
PAIR="v056_pair99"
IDS={REPLAY:"protocol96",FIT:"train97",DEV:"trial98",ROOTS:"roots98",PAIR:"trial98"}
FROZEN="f784556ba4704f2b0884f5b15647c0a66e8646e1b30e7c6cc5208bccd5a89a62"
REVISION="c994dc2b25e9b8c696bb0faada54fd86d2e36e52"
GROUPS=("Hand","Mean","PredGoal","NoFeedback","Split","I00","BC")
SEEDS=(3072,3073)


def receipts(run,*stages):
    return ["runs/research/"+run+"/"+f for f in ("plan.json","state.json",*(
        "attempts/"+s+"/1/out/result.json" for s in stages))]


def contract(run,files,costs,objective,**kw):
    check90()
    assert digest(ROOT/"runs/research"/PRIOR/"plan.json")==FROZEN
    assert artifact(PRIOR,"verify")["statistics"]["episodes"]==480
    assert artifact(PREV,"evaluate")==artifact(PREV,"verify")
    paths=list(files)+["src/protocol96.py"]+[str(AUTHOR/f) for f in FILES]
    paths+=receipts(PREV,"pilot","fit","evaluate","verify")+receipts(PRIOR,"verify")
    plan=p.campaign(run,paths,costs,objective,**kw)
    plan["campaign"].update(prior=REVISION,prior_sha=FROZEN,author_revision=COMMIT,
         policy="Only deployable observations; no blind access, no robot; all assigned failures preserved")
    for t in plan["tasks"]:
        t["script"]="src/protocol96.py"
    return plan


def design():
    from robotdata91 import inputs91
    paths=inputs91()+["weights/"+PREV+f"/{k}_{s}.pt" for k in GROUPS for s in SEEDS]
    return contract(REPLAY,paths,dict(unit={},pilot={},fit={},evaluate={},verify={}),
        "Where do the old predictions depart from issued expert actions? Development tapes only.",
        hypothesis="Hand misses the approach endpoint and closure even before long closed-loop drift",
        criterion="All 14 prior weights authenticated. 10 development roots, common inputs, all 114 packets replayed twice.",
        groups=list(GROUPS),training=list(SEEDS),probe=[35,50,65,75,85],episodes=0,gpu_seconds=0,
        outcome="Position error, signed height and grip deficit compared to issued commands. Descriptive only.")


def predict():
    import torch
    import fit92
    import robot92 as r
    torch.set_num_threads(2)
    pool=fit92.prepare("cpu")
    assert pool[3]==artifact(PREV,"pilot")["meta"]
    models=artifact(PREV,"fit")
    old=artifact(PREV,"verify")
    data={}
    with torch.inference_mode():
        for name in GROUPS:
            for seed in SEEDS:
                key=r.key92(name,seed)
                path=ROOT/"weights"/PREV/(key+".pt")
                assert models[key]["sha"]==digest(path)
                m=r.restore92(path,"cpu")
                b=pool[int(name=="NoFeedback")][1]
                vals={k:v.flatten(0,1) for k,v in b.items()}
                predictions=[]
                for i in range(0,1140,190):
                    x={k:vals[k][i:i+190] for k in r.ds.INPUT}
                    if name in r.BASELINES:
                        out=m(**x)[0]
                    else:
                        z=m.state(x)
                        g=m.target(z,x)
                        a=vals["history"][i:i+190].reshape(-1,1,70)
                        pred=m.core.intent_actor.action_mean(z,g-z,m.core.action_encoder(a)[:,0])
                        out=r.base92(x,m.beta,name)+r.ds.decode91(pred.reshape(-1,5,14),r.stats92(m))
                    predictions.append(out)
                y=torch.cat(predictions).reshape_as(b["y"])
                error=y-b["y"]
                assert torch.isfinite(y).all()
                mean=float(error.view(10,114,5,2,7)[...,:3].norm(dim=-1).mean()*1000)
                assert abs(mean-old[key]["xyz_mm"])<.0001
                steps={}
                for t in (35,50,65,75,85):
                    q=(t-21)//5
                    delta=error[:,q,4,7:]
                    steps[str(t)]=dict(xy=delta[:,:2].norm(dim=-1).mul(1000).tolist(),
                        dz=delta[:,2].mul(1000).tolist(),command=y[:,q,4,13].tolist(),
                        teacher=b["y"][:,q,4,13].tolist())
                data[key]=dict(xyz=mean,steps=steps)
    return dict(models=data,roots=pool[3]["dev_seeds"])


def execute(stage,plan):
    if stage=="unit":
        from robotdata91 import INPUT
        assert set(INPUT)=={"views","robot","ids","skills","goals","prev"}
        return dict(verified=True)
    if stage=="pilot":
        meta=artifact(PREV,"pilot")["meta"]
        assert len(set(meta["train_seeds"]+meta["excluded_train_seeds"]+meta["dev_seeds"]))==80
        return dict(dev=meta["dev_seeds"])
    if stage=="fit":
        return dict(updates=0)
    score=predict()
    if stage=="verify":
        assert load(ROOT/"runs/research"/REPLAY/"attempts/evaluate/1/out/result.json")["result"]==score
    return score


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update(IDS)
    p.main(sys.argv[1:])
