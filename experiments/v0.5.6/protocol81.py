"""Controlled A10 entry for V056 and the retrospective hierarchical pilot.

The heterogeneous studies use independent result adapters. Neither a process
exit nor a completed simulation grants a positive finding.
"""
import importlib
import json
import os
from pathlib import Path
import sys
import time
import science_runner as runner
from protocol72 import ROOT, checks, load, digest, run_many
from screen72 import local_dependencies

STUDIES={
    "v056_anchor81":"anchor81",
    "v056_confirm82":"confirm82",
    "v056_transfer83":"adapt83",
    "v056_motion84":"motion84",
    "v056_control85":"control85",
    "v06_hjepa86":"adapt86",
}


def campaign(name, files, costs, objective, **protocol):
    assert name in STUDIES and objective and protocol.get("criterion") and protocol.get("hypothesis")
    inputs=set(files)|{"src/protocol81.py","src/"+STUDIES[name]+".py",
            "artifacts/v01/split.json","logs/v055c_design.json","runs/v055i_screen/main.json",
            "runs/research/v055i_screen/plan.json","runs/research/v055i_screen/state.json"}
    inputs.update(local_dependencies(inputs))
    tasks=[]
    budget={}
    assert list(costs)==["unit","pilot","fit","evaluate","verify"]
    for stage,cost in costs.items():
        cost=cost or {"cpu":1}
        for key,n in cost.items():
            budget[key]=budget.get(key,0)+n
        tasks.append(dict(id=stage,needs=[tasks[-1]["id"]] if tasks else [],cost=cost,attempts=1,
             script="src/protocol81.py",args=[stage],outputs=["result.json"]))
    return dict(run_id=name,inputs=sorted(inputs),budget=budget,tasks=tasks,
        campaign=dict(blind_access=False,objective=objective,prior="49a0507 V055 supplement III",
                      domain="simulation or recorded demonstrations only",**protocol))


def prior():
    prev=ROOT/"runs/research/v055i_screen"
    sha="61cd3569bc7aeffa6b4c5a376daeae00682453210f88ffa6e7bf412aedad8dc4"
    assert digest(prev/"plan.json")==sha and load(prev/"state.json")["status"]=="done"
    assert digest(ROOT/"artifacts/v01/split.json")==load(prev/"plan.json")["files"]["artifacts/v01/split.json"]
    assert digest(ROOT/"runs/v055i_screen/main.json")==load(ROOT/"runs/v055i_screen/evidence.json")["scores"]["main"]


def main(args):
    checks()
    prior()
    running="HJ_TASK_ID" in os.environ
    name=os.environ["HJ_RUN_ID"] if running else args[1]
    module=importlib.import_module(STUDIES[name])
    folder=ROOT/"runs/research"/name
    if running:
        stage=args[0]
        assert os.environ["HJ_TASK_ID"]==stage
        out=Path(os.environ["HJ_TASK_DIR"])
        assert out.resolve().is_relative_to(folder) and digest(folder/"plan.json")==os.environ["HJ_PLAN_SHA256"]
        plan=load(folder/"plan.json")["plan"]
        assert plan==module.design()
        start=time.time()
        record=module.execute(stage,plan)
        assert record and plan==module.design()
        runner.save(out/"result.json",dict(stage=stage,plan=os.environ["HJ_PLAN_SHA256"],
                    elapsed_s=time.time()-start,result=record))
    elif args[0]=="freeze":
        plan=module.design()
        assert name==plan["run_id"] and plan["campaign"]["blind_access"] is False
        print(json.dumps(dict(plan_sha256=runner.freeze(plan,folder),budget=plan["budget"])))
    elif args[0]=="run":
        state=runner.run(folder,args[2])
        assert state["status"]=="done" and "verify" in state["accepted"]
        print("VERIFIED",name,state["remaining"])
    else:
        raise ValueError(args)


if __name__=="__main__":
    main(sys.argv[1:])
