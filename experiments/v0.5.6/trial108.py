"""Run the unreduced development ablations, then the held-out reference ladder."""
import os
import sys
import random
from roots108 import scoped,a
from schedule68 import sort,finished
from baseline62 import save
from protocol107 import (ROOT,SEEDS,FIT,DEV,PAIR,ROOTS,DG,DT,PG,PT,contract,config,
                         bounded,run_many,artifact,receipts,digest,load)
from protocol100 import inputs, DEV_ANCHOR
from policy107 import key
import runtime108
import stats109


def active():
    name=os.environ["HJ_RUN_ID"] if "HJ_TASK_ID" in os.environ else sys.argv[2]
    assert name in (DEV,PAIR)
    return name


def design():
    run=active()
    cfg=config()
    dev=run==DEV
    groups,tests,roots=(DG,DT,cfg["dev"]) if dev else (PG,PT,cfg["layouts"])
    if dev:anchors=[DEV_ANCHOR]
    else:
        with scoped(roots):
            assert artifact(ROOTS,"verify")==dict(prefix=a.inspect(),roots=roots)
            anchors=[c["run"] for c in a.batches()]
    assert artifact(FIT,"evaluate")==artifact(FIT,"verify")
    weights=artifact(FIT,"fit")
    jobs=[]
    for panel,anchor in enumerate(anchors):
        for seed in SEEDS:
            for group in groups:
                tag=key(group,seed)
                record=weights[tag]
                name=f"{run}_{group}_{seed}_{panel}"
                j=sort(anchor,name,group,seed,record["sha"],tag,record["source"],str(panel))
                assert j["seeds"]==roots[10*panel:10*panel+10]
                jobs.append(dict(j,use="one",fallback=True))
    assert len(set(j["run"] for j in jobs))==len(jobs)==(10 if dev else 16)
    random.Random(5610802 if dev else 5610902).shuffle(jobs)
    files=inputs(anchors)+[runtime108.DEV]+receipts(FIT,"fit","evaluate","verify")
    if not dev:files+=receipts(ROOTS,"verify")+receipts(DEV,"verify")
    files+=["src/"+k for k in ("launch108.sh","probe108.py","live108.py","test_stats109.py","test_live108.py",
            "test_policy107.py","test_vision100.py","test_stats104.py","trace87.py","cross99.py","vision100.py","stats104.py")]
    files+=["weights/"+j["dir"]+"/"+j["key"]+".pt" for j in jobs]
    return contract(run,files,dict(unit={},pilot={},fit={},evaluate=dict(episodes=10*len(jobs),
             gpu_seconds=cfg["allocation"][run]),verify={}),
         "Frozen C101 vs stages G3 to G6" if dev else "Reference attenuation at the same G6 weights vs C101",
         hypothesis="Multiscale, object and executable supervision may improve physical success." if dev else
                    "New goals may improve success at 25% and may lose accuracy as the reference is removed.",
         criterion=cfg["primary"],primary="event",groups=list(groups),tests=list(tests),
         training=list(SEEDS),layouts=roots,jobs=jobs,reference={g:stats109.REFERENCE[g] for g in groups},
         control="Native dynamics, 20 settled + 114 x 5, measured feedback, one packet, vision100 active. No recovery.")


def execute(stage,plan):
    run=active()
    c=plan["campaign"]
    tasks=c["jobs"]
    out=ROOT/"runs"/run
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_live108","test_stats109","test_policy107",
                  "test_audit93","test_vision100","test_measure96"]],False)
        return dict(ok=True)
    if stage=="pilot":
        return dict(smoke=runtime108.verify([j for j in tasks if j["panel"]=="0"]))
    if stage=="fit":
        weights={}
        for j in tasks:
            assert j["weights"]==digest(ROOT/"weights"/j["dir"]/(j["key"]+".pt"))
            weights[j["key"]]=j["weights"]
        assert len(weights)==(10 if run==DEV else 4)
        return dict(weights=weights,updates=0)
    if stage=="evaluate":
        out.mkdir()
        save(out/"schedule.json",tasks)
        bounded([["bash","src/launch108.sh",str(i),run] for i in range(4)])
        assert all(finished(j) for j in tasks)
        return dict(episodes=len(tasks)*10,schedule=digest(out/"schedule.json"))
    assert stage=="verify" and load(out/"schedule.json")==tasks
    from live108 import replay
    data=replay(tasks)
    assert [b["job"] for b in data["records"]]==[j["run"] for j in tasks]
    for b,j in zip(data["records"],tasks):
        assert [r["seed"] for r in b["rows"]]==j["seeds"]
        assert b["selected"]==[1140,0] and max(b["first"].values())<1.e-6
        assert b["reference_coefficient"]==c["reference"][j["policy"]]
        assert all(r["total"]==7980 and r["task_edits"]==0 for r in b["rows"])
    args=(c["layouts"],c["groups"],c["training"],c["tests"])
    data["statistics"]=stats109.analyze(data["records"],*args)
    stats109.verify(data["records"],data["statistics"],*args)
    return data
