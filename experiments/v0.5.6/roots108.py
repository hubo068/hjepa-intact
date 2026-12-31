"""Capture disjoint, common 20-step prefixes after developer scoring."""
from unittest.mock import patch
import anchor81 as a
from protocol107 import ROOT,ROOTS,DEV,FIT,contract,receipts,artifact,load
from protocol107 import config as scope,bounded,AUTH


def scoped(layouts):
    return patch.multiple(a,RUN=ROOTS,COUNT=len(layouts),LAYOUTS=layouts,OUT=ROOT/"runs"/ROOTS)


def design():
    cfg=scope()
    roots=cfg["layouts"]
    paths=a.inputs()+[AUTH,"runs/v055i_screen/schedule.json","logs/v055f_selection.json",
          "src/test_feedback72.py","src/probe72.py","src/launch72.sh","src/plan66.py",
          "runs/research/v056_anchor89/plan.json","src/protocol107.py"]
    paths+=receipts("v056_pair104","verify")+receipts("v056_pair99","verify")+receipts(DEV,"verify")+receipts(FIT,"verify")
    assert artifact(DEV,"verify")["statistics"]["episodes"]==100
    with scoped(roots):
        jobs=a.batches()
    return contract(ROOTS,paths,dict(unit={},pilot={},fit={},evaluate=dict(captures=len(roots),
         gpu_seconds=cfg["allocation"][ROOTS]),verify={}),"New paired sort_blocks prefixes",
         hypothesis="All groups can use the very same physical prefix and camera history.",
         criterion="No repeated roots, all settling snapshots present. Never replace a low score.",
         layouts=roots,panels=jobs)


def execute(stage,plan):
    roots=scope()["layouts"]
    with scoped(roots):
        assert plan["campaign"]["panels"]==a.batches()
        if stage=="pilot":
            from extend89 import ALL
            assert len(roots)==20
            assert set(list(ALL)+artifact("v056_pair104","verify")["statistics"]["seeds"]+artifact("v056_pair99","verify")["statistics"]["seeds"]).isdisjoint(roots)
        if stage=="evaluate":
            assert load(a.OUT/"schedule.json")==a.batches()
            bounded([["bash","src/launch72.sh",str(i),ROOTS] for i in range(len(a.batches()))])
            stage="verify"
        return a.execute(stage,plan)
