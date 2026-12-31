"""Paired full physical episodes, with independent per-packet and per-root verification."""
import os
import random
import sys
from protocol96 import contract,ROOT,FIT,PREV,PAIR,ROOTS,DEV,receipts,load,digest,artifact,run_many
from budget97 import scope,bounded,AUTH
from roots98 import scoped,a
from train97 import key
from stats96 import MAIN,analyze
from baseline62 import save
from schedule68 import sort,finished
import runtime98

DEV_ANCHOR="v055c_dev_capture"


def active():
    name=os.environ["HJ_RUN_ID"] if "HJ_TASK_ID" in os.environ else sys.argv[2]
    assert name in (DEV,PAIR)
    return name


def panel(run,cfg):
    if run==DEV:
        return ([DEV_ANCHOR],artifact(PREV,"pilot")["meta"]["dev_seeds"],
                cfg["dev_groups"],cfg["dev_seeds"],[])
    with scoped(cfg["layouts"]):
        assert artifact(ROOTS,"verify")==dict(prefix=a.inspect(),roots=cfg["layouts"])
        anchors=[c["run"] for c in a.batches()]
    return anchors,cfg["layouts"],cfg["main"],cfg["seeds"],cfg["tests"]


def jobs(run,anchors,layouts,groups,seeds):
    trained={b:artifact(b,"fit") for b in (FIT,PREV)}
    tasks=[]
    for panel,anchor in enumerate(anchors):
        for seed in seeds:
            for name in groups:
                source=PREV if name in MAIN[4:] else FIT
                k=key(name,seed)
                v=trained[source][k]
                assert v["name"]==name and v["seed"]==seed
                assert v["draw"]==trained[PREV][key("BC",seed)]["draw"]
                j=sort(anchor,f"{run}_{k}_{panel}",name,seed,v["sha"],k,source,str(panel))
                assert j["seeds"]==layouts[10*panel:10*panel+10]
                tasks.append(dict(j,use="one"))
    random.Random(569802 if run==DEV else 569803).shuffle(tasks)
    return tasks


def design():
    run,cfg=active(),scope()
    anchors,layouts,groups,seeds,tests=panel(run,cfg)
    tasks=jobs(run,anchors,layouts,groups,seeds)
    assert artifact(FIT,"evaluate")==artifact(FIT,"verify")
    files=[AUTH,runtime98.DEV,"cache/v055c/dino65.pt"]+receipts(FIT,"fit","evaluate","verify")
    if run==PAIR:
        files+=receipts(ROOTS,"verify")+receipts(DEV,"verify")
    files+=["src/"+k for k in ("launch98.sh","probe98.py","probe68.py","probe72.py","live98.py",
        "audit93.py","runtime98.py","test_actor97.py","test_measure96.py","test_stats96.py",
        "test_audit93.py","sensor65.py","score65.py","schedule68.py","closed65.py","audit66.py",
        "assess67.py","measure96.py","deploy68.py","bench58.py")]
    for anchor in anchors:
        d="runs/"+anchor+"/"
        files.extend(d+f for f in ("state.npz","fork.npz","config.json","tx62.npz"))
        files.extend(d+f"{i}_{q:03}_{v}.jpg" for i in range(10) for q in range(5) for v in range(3))
        files.append("logs/"+anchor+".exit")
    files.extend("weights/"+j["dir"]+"/"+j["key"]+".pt" for j in tasks)
    assert len(set(j["run"] for j in tasks))==len(tasks)
    return contract(run,files,dict(unit={},pilot={},fit={},evaluate=dict(episodes=len(tasks)*10,
        gpu_seconds=cfg["allocation"][run]),verify={}),"Factorial developer screen" if run==DEV else
        "Independent paired Full vs loss ablations and legacy reference methods",
        hypothesis="Mean regression and predicted goals reduce undertravel; full auxiliary losses increase complete physical event success.",
        criterion=cfg["primary"] if run==PAIR else "All eight factor cells, descriptive only. Locked main groups regardless of development outcome.",
        primary="event" if run==PAIR else "red pickup and grip timing (descriptive)",
        groups=groups,layouts=layouts,training=seeds,tests=tests,jobs=tasks,budget_policy=cfg,
        control="20 steps settle + 114 full 5x14 packets; no recovery. DINO on GPU, actor on CPU. Fixed dispatch, Hand25 except explicit issued-origin intervention.",
        contrast="No new baseline fitting. Use authentic same 34 trajectories, 600 exact draws and two seeds from v056_fit92. All main variants use Hand25.")


def execute(stage,plan):
    c=plan["campaign"]
    run=active()
    out=ROOT/"runs"/run
    tasks=c["jobs"]
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_actor97","test_measure96","test_stats96","test_audit93"]],False)
        return dict(ok=True)
    if stage=="pilot":
        return runtime98.verify([j for j in tasks if j["panel"]=="0"])
    if stage=="fit":
        weights={}
        for j in tasks:
            assert j["weights"]==digest(ROOT/"weights"/j["dir"]/(j["key"]+".pt"))
            weights[j["key"]]=j["weights"]
        assert len(weights)==len(c["training"])*len(c["groups"])
        return dict(updates=0,weights=weights)
    if stage=="evaluate":
        out.mkdir()
        save(out/"schedule.json",tasks)
        bounded([["bash","src/launch98.sh",str(i),run] for i in range(4)])
        assert all(finished(j) for j in tasks)
        return dict(episodes=len(tasks)*10,schedule=digest(out/"schedule.json"))
    assert stage=="verify" and load(out/"schedule.json")==tasks
    from live98 import replay
    data=replay(tasks)
    data["statistics"]=analyze(data["records"],c["layouts"],c["groups"],c["training"],c["tests"])
    return data
