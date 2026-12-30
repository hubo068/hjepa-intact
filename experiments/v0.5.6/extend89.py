"""Size extension before inspection of the first stratum, with one pooled family.

Run as its own registered entry. Use the existing capture and Hand25 adapters
unchanged under a process-local study configuration. Do not resubmit stratum 1.
"""
import os
import random
import sys
from unittest.mock import patch
from contextlib import contextmanager
import protocol81 as main81
import anchor81 as anchor
import confirm82 as confirm
from stats82 import analyze82
from protocol81 import ROOT,digest,load

CAP="v056_anchor89"
RUN="v056_expand89"
FIRST="v056_confirm82"
VERSION="42e3eddc4d6b9a8078b4dab64ec52226cd83f8f051e49cee416ef5940ae6048f"
PRIOR=ROOT/"runs/research"/FIRST
SELECTION=560812
ALL=random.Random(SELECTION).sample(range(96000000,99000000),70)
EXTRA=ALL[20:]
TESTS=["Fwd-I00","Fwd-BC"]


def study():
    k=os.environ["HJ_RUN_ID"] if "HJ_TASK_ID" in os.environ else sys.argv[2]
    assert k in (CAP,RUN)
    return k


def contract():
    assert len(set(ALL))==70 and ALL[:20]==anchor.LAYOUTS
    assert digest(PRIOR/"plan.json")==VERSION
    c=load(PRIOR/"plan.json")["plan"]["campaign"]
    assert c["tests"]==TESTS and c["primary"]=="bridge" and c["alpha"]==.05
    assert c["layouts"]==ALL[:20] and c["training"]==list(range(721,726))==anchor.SEEDS
    assert c["groups"]==["BC","I00","Fwd"]==anchor.MODELS
    return dict(first=FIRST,sha256=VERSION,first_layouts=ALL[:20],ordered_layouts=ALL,
        new_layouts=EXTRA,primary="bridge",alpha=.05,tests=TESTS,adjustment="Holm 2",
        endpoint="20+50 roots x 5 paired trained seeds x 3 frozen controllers. 1050 total, only 750 new.",
        power="10 percentage points, 80 percent target at conservative Bonferroni normal approximation",
        analysis="analyze82 on 70 roots in order, 20000 root bootstraps, exact paired root sign flips",
        boundary="No interim score used. Report both strata descriptively. No stopping or new tests.",
        criterion="Report positive pooled bridge contrast only at Holm p<.05. Event is secondary.")


@contextmanager
def settings():
    with patch.multiple(anchor,RUN=CAP,COUNT=50,LAYOUTS=EXTRA,OUT=ROOT/"runs"/CAP), \
         patch.multiple(confirm,RUN=RUN,CAPTURE=CAP,LAYOUTS=EXTRA,OUT=ROOT/"runs"/RUN):
        yield anchor if study()==CAP else confirm


def design():
    combined=contract()
    extra=["src/extend89.py","src/confirm82.py","src/anchor81.py","src/stats82.py",
           "runs/research/"+FIRST+"/plan.json"]
    if study()==RUN:
        extra.extend("runs/research/"+FIRST+"/"+n for n in (
            "state.json","attempts/verify/1/out/result.json","attempts/fit/1/out/result.json"))
    with settings() as adapter:
        plan=adapter.design()
        if study()==RUN:
            for b in anchor.batches():
                extra.extend("runs/"+b["run"]+f"/{i}_{q:03}_{v}.jpg"
                             for i in range(10) for q in range(5) for v in range(3))
                extra.append("logs/"+b["run"]+".exit")
    deps=set(plan["inputs"])|set(extra)
    plan["inputs"]=sorted(deps|set(main81.local_dependencies(deps)))
    plan["campaign"].update(pooled=combined,authority="approved 70 roots cumulative, 50 additional only")
    for node in plan["tasks"]:
        node["script"]="src/extend89.py"
    return plan


def execute(stage,plan):
    assert plan["campaign"]["pooled"]==contract()
    if study()==RUN:
        assert confirm.artifact(FIRST,"fit")["locked"]==confirm.frozen_fits()
    with settings() as adapter:
        result=adapter.execute(stage,plan)
    if study()==RUN and stage=="verify":
        old=confirm.artifact(FIRST,"verify")
        rows=[r for s in (old,result) for batch in s["records"] for r in batch["rows"]]
        assert len(rows)==1050
        result["pooled"]=analyze82(rows,ALL,anchor.SEEDS,anchor.MODELS,TESTS)
    return result


if __name__=="__main__":
    main81.STUDIES.update({CAP:"extend89",RUN:"extend89"})
    main81.main(sys.argv[1:])
