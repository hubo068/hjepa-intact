"""Capture prefixes before Isaac policies can see any of the new roots."""
from unittest.mock import patch
import anchor81 as a
from protocol90 import ROOT,load,contract,bounded,artifact
from stats94 import LAYOUTS,ONLINE,SEEDS,TESTS
from robot92 import CAPTURE,FIT


def scoped():
    return patch.multiple(a,RUN=CAPTURE,COUNT=len(LAYOUTS),LAYOUTS=LAYOUTS,OUT=ROOT/"runs"/CAPTURE)


def design():
    paths=a.inputs()+["runs/v055i_screen/schedule.json","logs/v055f_selection.json",
          "src/test_feedback72.py","src/probe72.py","src/launch72.sh","src/plan66.py",
          "runs/research/v056_anchor89/plan.json","runs/research/"+FIT+"/plan.json"]
    with scoped():
        jobs=a.batches()
    return contract(CAPTURE,paths,dict(unit={},pilot={},fit={},evaluate=dict(captures=20,gpu_seconds=1200),verify={}),
       "Acquire common settling prefixes, no physical policy evaluation before schedule freeze",
       hypothesis="The same captured prefix is reusable for each of the twelve policies",
       criterion="20 unique, fresh roots and complete 20-step traces, no root replacement",
       layouts=LAYOUTS,selection=569301,panels=jobs,groups=list(ONLINE),training=list(SEEDS),tests=list(TESTS))


def execute(stage,plan):
    with scoped():
        assert plan["campaign"]["panels"]==a.batches()
        if stage=="pilot":
            import extend89
            assert set(extend89.ALL).isdisjoint(LAYOUTS)
            assert artifact(FIT,"verify")==artifact(FIT,"evaluate")
        if stage=="evaluate":
            assert load(a.OUT/"schedule.json")==a.batches()
            bounded([["bash","src/launch72.sh",str(rank),CAPTURE] for rank in range(2)],600)
            stage="verify"
        return a.execute(stage,plan)
