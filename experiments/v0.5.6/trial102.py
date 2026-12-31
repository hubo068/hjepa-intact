"""Frozen III development and held-out panels."""
import os
import random
import sys
import numpy as np
from protocol100 import (ROOT,FIT,DEV,ROOTS,PAIR,AUTH,OLDDEV,LEGACY as PREV,MAIN,SEEDS,TESTS,
    config,DEVGROUPS,DEV_ANCHOR,artifact,load,digest,run_many,receipts,contract,inputs,execute_schedule)
from roots103 import scoped,a
from schedule68 import sort
from train97 import key
from stats104 import analyze,loss_cube
import runtime102,vision100

def active():
    name=os.environ["HJ_RUN_ID"] if "HJ_TASK_ID" in os.environ else sys.argv[2]
    assert name in (DEV,PAIR)
    return name


def panel(run,cfg):
    if run==DEV:
        return ([DEV_ANCHOR],artifact(PREV,"pilot")["meta"]["dev_seeds"],
                list(DEVGROUPS),[SEEDS[0]],[])
    with scoped(cfg["layouts"]):
        assert artifact(ROOTS,"verify")==dict(prefix=a.inspect(),roots=cfg["layouts"])
        anchors=[c["run"] for c in a.batches()]
    return anchors,cfg["layouts"],cfg["main"],cfg["seeds"],cfg["tests"]


def jobs(run,anchors,layouts,groups,seeds):
    trained=artifact(FIT,"fit")
    tasks=[]
    for panel,anchor in enumerate(anchors):
        for seed in seeds:
            for name in groups:
                k=key(name,seed)
                v=trained[k]
                assert v["name"]==name and v["seed"]==seed
                assert v["draw"]==trained[key("BC",seed)]["draw"]
                j=sort(anchor,f"{run}_{k}_{panel}",name,seed,v["sha"],k,v["source"],str(panel))
                assert j["seeds"]==layouts[10*panel:10*panel+10]
                tasks.append(dict(j,use="one",fallback=run==PAIR))
    random.Random(5610202 if run==DEV else 5610402).shuffle(tasks)
    return tasks


def earlier():
    return [b for b in artifact(OLDDEV,"verify")["records"] if b["rows"][0]["group"] in ("C101","Full")]


def design():
    run,cfg=active(),config()
    anchors,layouts,groups,seeds,tests=panel(run,cfg)
    tasks=jobs(run,anchors,layouts,groups,seeds)
    assert artifact(FIT,"evaluate")==artifact(FIT,"verify")
    files=inputs(anchors)+[runtime102.DEV]+receipts(FIT,"fit","evaluate","verify")
    if run==PAIR:
        files+=receipts(ROOTS,"verify")+receipts(DEV,"verify")
    else:
        files+=vision100.inputs()+["runs/"+b["job"]+"/deployed.npz" for b in earlier()]
    files+=["src/"+k for k in ("launch102.sh","probe102.py","live102.py","test_net101.py",
        "test_stats104.py","test_vision100.py","trace87.py")]
    files.extend("weights/"+j["dir"]+"/"+j["key"]+".pt" for j in tasks)
    assert len(set(j["run"] for j in tasks))==len(tasks)==(8 if run==DEV else 72)
    return contract(run,files,dict(unit={},pilot={},fit={},evaluate=dict(episodes=len(tasks)*10,
        gpu_seconds=cfg["allocation"][run]),verify={}),"Motion-loss attribution" if run==DEV else
        "Common visual history and visual-inverse auxiliary losses on new roots",
        hypothesis="Holding emphasis and removing next-state tracking shortcuts can improve true physical success",
        criterion=cfg["principal"] if run==PAIR else "Factorial loss decomposition on common 10 roots. No score-dependent tuning.",
        primary="event" if run==PAIR else "descriptive",
        groups=groups,layouts=layouts,training=seeds,tests=tests,jobs=tasks,
        control="Shared 20-step prefix, 114 packets. Frozen first assignment and safety. New locator shadowed on development, applied across the entire independent panel.")


def validate_first(data):
    import robotdata91
    combined=earlier()+data["records"]
    assert len(combined)==10
    first=None
    for b in combined:
        f=ROOT/"runs"/b["job"]/"deployed.npz"
        assert digest(f)==b["source"]["deployed.npz"]
        with np.load(f) as arr:
            values=[arr[k][:,0] for k in robotdata91.INPUT]
        if first is None:
            first=values
        for x,y in zip(first,values):
            np.testing.assert_array_equal(x,y)
    return len(combined)


def execute(stage,plan):
    c=plan["campaign"]
    run=active()
    tasks=c["jobs"]
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_net101","test_measure96","test_stats104","test_audit93","test_vision100"]],False)
        return dict(ok=True)
    if stage=="pilot":
        info=runtime102.verify([j for j in tasks if j["panel"]=="0"])
        return dict(smoke=info,stress=vision100.stress() if run==DEV else None)
    if stage=="fit":
        weights={}
        for j in tasks:
            assert j["weights"]==digest(ROOT/"weights"/j["dir"]/(j["key"]+".pt"))
            weights[j["key"]]=j["weights"]
        assert len(weights)==len(c["training"])*len(c["groups"])
        return dict(updates=0,weights=weights)
    from live102 import replay
    data=execute_schedule(run,stage,tasks,"launch102.sh",replay)
    if stage=="verify":
        data["statistics"]=analyze(data["records"],c["layouts"],c["groups"],c["training"],c["tests"])
        if run==DEV:
            data["common"]=validate_first(data)
            data["cube"]=loss_cube(data,artifact(OLDDEV,"verify"))
    return data
