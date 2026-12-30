"""Daily V0.5.5 branch for the train-calibrated hazard and learned skill head."""
import json
import os
from pathlib import Path
import subprocess
import sys

from protocol72 import contract, node, ROOT
from science_checks import load,digest,require

RUN="v055i_risk"
CODE="""branch74 switch74 metrics74 hazard74 test_hazard74 dataset69 predict69
extract68 schedule68 design65 baseline62 fit65 score65 score51 objects68
net65 sensor65 calibrate65 intact extract65""".split()


def protocol(run, extra):
    tags=[f"train{i:02d}" for i in range(7)]+["dev"]
    inputs=["src/"+name+".py" for name in CODE]
    for tag in tags:
        inputs+=["cache/v055c/"+tag+".json"]
        inputs+=["cache/v055f/"+prefix+tag+".json" for prefix in ("fix_","label_","label_fix_")]
        if extra:
            inputs.append("cache/v055i/retry_"+tag+".json")
    if extra:
        inputs+=["src/collect73.py","src/teacher73.py","logs/v055i_retry.json"]
    cfg=load(ROOT/"logs/v055g_screen.json")
    inputs+=["runs/v055g_report/"+j["run"]+".json" for j in cfg["jobs"] if j["policy"]=="Split"]
    inputs.append("runs/v055g_report/forecasts.json")
    return contract(run,"Closed-loss warnings, train-only cross-fitting; skill transition learner on baseline only",
            inputs,[node("unit",[]),node("fit",["unit"],updates=1750 if extra else 3250,cpu=1),
                    node("verify",["fit"])], folds=7,steps=250,fold_seeds=list(range(7410,7417)),
            switch_seed=None if extra else 7401,switch_steps=0 if extra else 1500,extra_retry=extra,
            heldout="dev10 separate regular and intervention; old Split 40 layouts x 4 seeds retrospective only",
            hypothesis="alarms reduce missed closed separations at controlled all-active warning frequency",
            criterion="20-step risk recall > 0, all-active FP windows <= 1 per episode, old Split",
            limits="no action changes from alarms; colour dispatch unchanged for learned skills",
            action="preserve all actual failures and full denominators, no outcome tuning",
            training="seven blocked folds grouped by root; fit calibration and threshold on train OOF only")


def design():
    return protocol(RUN,False)


def execute(stage,plan):
    extra=plan["campaign"]["extra_retry"]
    out=Path("runs")/plan["run_id"]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    def run(*args):
        subprocess.run([sys.executable,"-B",*args],check=True,env=env)
    if stage=="unit":
        require(not out.exists(),"existing branch")
        run("-m","unittest","test_hazard74")
        return dict(unit="PASS",extra=extra)
    require(stage in ("fit","verify"),"unexpected phase")
    args=["src/hazard74.py","--out",str(out)]
    if extra:
        args+=["--extra"]
    summary=out/"summary74.json"
    if stage=="verify":
        prev=Path(json.loads(os.environ["HJ_NEEDS"])["fit"])
        require(digest(summary)==load(prev/"result.json")["result"]["sha256"],"summary changed")
        args+=["--verify"]
    run(*args)
    res=load(summary)
    require(len(res["risk"]["training"])==7 and res["risk"]["steps"]==250 and
            res["extra"]==extra and (extra or res["switch"]["steps"]==1500),"budget")
    old=res["results"]["historical_split"]["20"]
    return dict(summary=summary.as_posix(),sha256=digest(summary),verified=stage=="verify",
                tp=old["risk"]["tp"],fn=old["risk"]["fn"],fp=old["risk"]["fp"],
                warned_events=old["physical"]["warned"],fp_per_episode=old["active"]["fp_per_episode"],
                research_target=old["risk"]["tp"]>0 and old["active"]["fp_per_episode"]<=1.)
