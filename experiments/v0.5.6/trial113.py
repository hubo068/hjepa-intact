"""V0.5.6 VI. Preset 24 development and 32 held-out ten-environment panels."""
import os
import random
import sys

from baseline62 import save
from schedule68 import sort, finished
from protocol100 import inputs
from protocol112 import (ROOT, SEEDS, FIT, DEV, PAIR, ROOTS, DEV_ANCHOR, contract, config,
                         bounded, run_many, artifact, receipts, digest, load)
from probe113 import PANELS
from roots113 import scoped, a, devices
from policy112 import key
import runtime113
import stats114


def active():
    name=os.environ["HJ_RUN_ID"] if "HJ_TASK_ID" in os.environ else sys.argv[2]
    assert name in (DEV, PAIR)
    return name


def design():
    run=active()
    cfg=config()
    dev=run==DEV
    groups,tests,roots=((stats114.DEVGROUPS, stats114.DEVTESTS, cfg["dev"]) if dev else
                        (stats114.MAIN, stats114.TESTS, cfg["layouts"]))
    assert tuple(SEEDS)==tuple(stats114.SEEDS)
    assert list(groups)==cfg["dev_groups" if dev else "main"]
    assert list(tests)==cfg["dev_tests" if dev else "tests"]
    if dev:
        # BC, I00 and Fwd previously ran here, but none of the present policies.
        old=artifact("v056_anchor89","verify")
        assert DEV_ANCHOR=="v056_anchor89_00_capture" and old["roots"][:10]==roots
        for filename,h in old["prefix"][DEV_ANCHOR].items():
            assert digest(ROOT/"runs"/DEV_ANCHOR/filename)==h
        anchors=[DEV_ANCHOR]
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
    count,_=PANELS[run]
    assert len(set(j["run"] for j in jobs))==len(jobs)==count
    assert len({(j["policy"],j["training"],s) for j in jobs for s in j["seeds"]})==count*10
    shuffle=5611302 if dev else 5611402
    random.Random(shuffle).shuffle(jobs)
    files=inputs(anchors)+[runtime113.DEV]+receipts(FIT,"fit","evaluate","verify")
    if dev:
        files+=receipts("v056_anchor89","verify")
    else:
        files+=receipts(ROOTS,"verify")+receipts(DEV,"verify")
    files+=["src/"+k for k in ("launch113.sh","probe113.py","live113.py","runtime113.py",
            "test_stats114.py","test_live113.py","test_vision100.py","trace87.py",
            "cross99.py","vision100.py","stats104.py","stats109.py","policy112.py")]
    files+=["weights/"+j["dir"]+"/"+j["key"]+".pt" for j in jobs]
    return contract(run,files,dict(unit={},pilot={},fit={},evaluate=dict(episodes=10*count,
             gpu_seconds=cfg["allocation"][run]),verify={}),
         "Ablate object-relative commands, normalization and hand separation" if dev else
         "Confirm preassigned relative action and reference comparisons on 20 new starts",
         hypothesis="Matched training may recover lost accuracy when reducing fitted reference. "
                    "Relative and two-hand terms may improve placement and reduce close approaches.",
         criterion=cfg["primary"],primary="event",groups=list(groups),tests=list(tests),
         training=list(SEEDS),layouts=roots,jobs=jobs,reference={g:stats114.REFERENCE[g] for g in groups},
         device_schedule=devices(run),shuffle=shuffle,
         control="Native dynamics, 20 settled + 114 x 5, measured feedback, one packet, vision100 active. No recovery.")


def execute(stage,plan):
    run=active()
    c=plan["campaign"]
    tasks=c["jobs"]
    out=ROOT/"runs"/run
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_live113","test_stats114",
                  "test_audit93","test_vision100","test_measure96"]],False)
        return dict(ok=True)
    if stage=="pilot":
        return dict(smoke=runtime113.verify([j for j in tasks if j["panel"]=="0"]))
    if stage=="fit":
        weights={}
        for j in tasks:
            assert j["weights"]==digest(ROOT/"weights"/j["dir"]/(j["key"]+".pt"))
            assert weights.setdefault(j["key"],j["weights"])==j["weights"]
        assert set(weights)=={key(group,seed) for group in c["groups"] for seed in SEEDS}
        return dict(weights=weights,updates=0)
    if stage=="evaluate":
        out.mkdir()
        save(out/"schedule.json",tasks)
        bounded([["bash","src/launch113.sh",str(i),run] for i in range(PANELS[run][1])])
        assert all(finished(j) for j in tasks)
        return dict(episodes=len(tasks)*10,schedule=digest(out/"schedule.json"))
    assert stage=="verify" and load(out/"schedule.json")==tasks
    from live113 import replay
    data=replay(tasks)
    assert [b["job"] for b in data["records"]]==[j["run"] for j in tasks]
    for b,j in zip(data["records"],tasks):
        assert [r["seed"] for r in b["rows"]]==j["seeds"]
        assert b["selected"]==[1140,0] and max(b["first"].values())<1.e-6
        assert b["reference_coefficient"]==c["reference"][j["policy"]]
        assert all(r["total"]==7980 and r["task_edits"]==0 for r in b["rows"])
    args=(c["layouts"],c["groups"],c["training"],c["tests"])
    data["statistics"]=stats114.analyze(data["records"],*args)
    stats114.verify(data["records"],data["statistics"],*args)
    return data
