"""Two unfiltered ten-layout captures, each at the shared 20-step boundary."""
from unittest.mock import patch
import sys

import anchor81 as a
from probe113 import PANELS, indices
from protocol112 import (ROOT, ROOTS, DEV, FIT, LIMITS, config, contract, receipts, artifact,
                         load, bounded, run_many)

EARLIER = ("v056_pair93", "v056_pair99", "v056_pair104", "v056_pair109")


def scoped(layouts):
    return patch.multiple(a,RUN=ROOTS,COUNT=len(layouts),LAYOUTS=layouts,OUT=ROOT/"runs"/ROOTS)


def devices(run):
    count, width = PANELS[run]
    n, seconds = LIMITS[run]
    assert n==width and n<=3 and seconds>5
    job_ids = indices(run)
    assert sorted(sum(job_ids, []))==list(range(count))
    return dict(visible=list(range(n)), withheld=[3], wall_limit=seconds,
                max_device_seconds=n*seconds, indices=job_ids)


def design():
    cfg=config()
    roots=cfg["layouts"]
    paths=a.inputs()+["runs/v055i_screen/schedule.json","logs/v055f_selection.json",
          "src/test_feedback72.py","src/probe72.py","src/launch113.sh","src/probe113.py",
          "src/test_live113.py","src/plan66.py","runs/research/v056_anchor89/plan.json","src/protocol112.py"]
    for name in (*EARLIER,DEV,FIT):
        paths+=receipts(name,"verify")
    assert artifact(DEV,"verify")["statistics"]["episodes"]==240
    with scoped(roots):
        jobs=a.batches()
    assert len(jobs)==PANELS[ROOTS][0] and len(set(roots))==len(roots)==20
    return contract(ROOTS,paths,dict(unit={},pilot={},fit={},evaluate=dict(captures=len(roots),
         gpu_seconds=cfg["allocation"][ROOTS]),verify={}),"Capture 20 common sort_blocks starts on devices 0 and 1",
         hypothesis="Each policy receives the identical physical prefix and observation history.",
         criterion="Disjoint, preassigned roots. Verify every snapshot before paired deployment.",
         layouts=roots,panels=jobs,device_schedule=devices(ROOTS))


def execute(stage,plan):
    cfg=config()
    roots=cfg["layouts"]
    with scoped(roots):
        assert plan["campaign"]["panels"]==a.batches()
        if stage=="unit":
            run_many([[sys.executable,"-B","-m","unittest","test_live113.Assignment"]],False)
        if stage=="pilot":
            from extend89 import ALL
            previous=set(ALL)|set(cfg["dev"])
            for name in EARLIER:
                previous.update(artifact(name,"verify")["statistics"]["seeds"])
            assert len(roots)==20 and previous.isdisjoint(roots)
        if stage=="evaluate":
            assert load(a.OUT/"schedule.json")==a.batches()
            bounded([["bash","src/launch113.sh",str(i),ROOTS] for i in range(PANELS[ROOTS][1])])
            stage="verify"
        return a.execute(stage,plan)
