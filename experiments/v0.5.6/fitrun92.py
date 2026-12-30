"""Freeze the entire training cohort before fitting any robot contender."""
import sys
import subprocess
import json
from protocol90 import contract,bounded,run_many,load,digest
from fit92 import (FIT,STEPS,BATCH,GROUPS,SEEDS,OUT,WEIGHTS,slots,fitted,
                  prepare,evaluate,ds,initialize,draw,update,logs,actor,sha,key92)
from robot92 import ONLINE,TESTS,MODE


def design():
    files=ds.inputs91()+["src/"+k+".py" for k in ("test_robotdata91","test_robot92","test_original90")]
    return contract(FIT,files,dict(unit={},pilot={},fit=dict(updates=len(slots())*STEPS,gpu_seconds=14400),
                     evaluate={},verify={}),"Adjacent original mechanisms and Split with identical teaching windows.",
        hypothesis="Frozen-DINO causal goal adaptation and sharing support skill execution under Hand25.",
        criterion="All weights, checkpoint and data checks required. Report all validation tracks and the registered Isaac cohort irrespective of error.",
        groups=list(GROUPS),seeds=list(SEEDS),steps=STEPS,batch=BATCH,online=list(ONLINE),use=MODE,
        contrasts=list(TESTS),roots="20 new paired roots from range 101000000..103999999 sampled by 569301",
        primary="event; Holm across six tests; no new tuning or ending based on dev performance",
        training="34 ordinary successful trajectories, all 107 exact 8-boundary windows, 112 transitions per step. No extra corrections.",
        optimization="AdamW 5e-4 wd .001 constant clip 1, float32 math attention. Equal examples and steps, unequal FLOPs.",
        mask="Three cameras pooled by frozen DINO; current and past five measured states, active arm, color, visual goal estimates and skill. No future image or evaluator signal at decision time.",
        intervention="Online Hand and Direct2 share weights; Copy2 repeats same two-block schedule without predicted state updates. Fixed dispatch, without recovery.")


def execute(stage,plan):
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_robotdata91","test_original90","test_robot92"]],False)
        return dict(passed=True)
    if stage=="pilot":
        pool=prepare("cpu")
        OUT.mkdir()
        WEIGHTS.mkdir()
        with (OUT/"data.json").open("x") as f:
            json.dump(pool[3],f,allow_nan=False)
        trace={}
        for n in GROUPS:
            m,a,b,stats=initialize(n,SEEDS[0],pool,"cpu")
            ix=draw(SEEDS[0])[0]
            seq,flat=ds.window91(a,ix[:,0].copy(),ix[:,1].copy())
            loss,t=update(m,seq,flat)
            loss.backward()
            trace[n]=logs(m)
        return dict(meta=pool[3],gradients=trace)
    if stage=="fit":
        bounded([[sys.executable,"-u","-B","src/fit92.py",str(i)] for i in range(4)],3600)
        return fitted()
    fitted()
    scores=evaluate()
    path=OUT/"offline.json"
    if stage=="evaluate":
        with path.open("x") as f:
            json.dump(scores,f,allow_nan=False)
    else:
        assert stage=="verify" and load(path)==scores
    return scores
