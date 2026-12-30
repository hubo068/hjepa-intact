"""Pinned PushT data and given-goal replay via the project runner."""
import sys
import os
from pathlib import Path
from protocol90 import contract,PUSH,bounded,run_many,digest,load
import pushfit90 as p

DATA="cache/v056/push90/pusht90.npz"
OUT=Path("runs")/PUSH


def design():
    assert digest(DATA)=="faac14ed1a054011e99b76e46dc347c45812c2b37b09dc690d78a9174e35bb9c"
    return contract(PUSH,["src/"+x+".py" for x in ("pusht90","test_pusht90","test_pushfit90","test_original90")]+[DATA],
        dict(unit={},pilot=dict(updates=1,gpu_seconds=180),fit=dict(updates=p.STEPS,gpu_seconds=1320),
             evaluate={},verify=dict(gpu_seconds=300)),
        "Replicate INTACT v2 training and Direct mechanisms at small scale",
        hypothesis="Changing predicted states affects the plan after the first packet.",
        criterion="Verify data, all six gradient paths, first action invariant and exact prediction replay. No success threshold.",
        settings=p.protocol(),data="LeWM-Lance conversion f15d59fd877b9556445a1209b2bc08891547380c; 72 train, 8 val")


def execute(stage,plan):
    if stage=="unit":
        os.environ["PUSH90_CACHE"]=DATA
        run_many([[sys.executable,"-B","-m","unittest","test_original90","test_pushfit90","test_pusht90"]],False)
        return dict(passed=True)
    if stage!="evaluate":
        args,seconds={"pilot":(["--smoke"],180),"fit":([],1320),"verify":(["--verify"],300)}[stage]
        bounded([[sys.executable,"-u","-B","src/pushfit90.py","--data",DATA,"--out",str(OUT),*args]],seconds)
        if stage=="pilot":
            return dict(steps=1,reused=False)
    rec=load(OUT/"summary.json")
    assert rec["weight_sha256"]==digest(OUT/"model.pt")
    assert rec["prediction_sha256"]==digest(OUT/"plan_predictions.npz")
    assert rec["validation"]["windows"]==64 and rec["fit"]["steps"]==128
    return rec
