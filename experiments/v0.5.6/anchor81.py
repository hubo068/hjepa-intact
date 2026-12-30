"""Capture-only job. New roots are selected before policy execution."""
import random
import sys
from pathlib import Path
from protocol81 import campaign,ROOT,load,digest,run_many
from pilot72 import inputs
from baseline62 import save,job
from schedule68 import finished

RUN="v056_anchor81"
OUT=ROOT/"runs"/RUN
COUNT=20
SELECTION=560812
LAYOUTS=random.Random(SELECTION).sample(range(96000000,99000000),COUNT)
MODELS=["BC","I00","Fwd"]
SEEDS=list(range(721,726))


def batches():
    return [dict(job(ROOT,"",LAYOUTS[i:i+10],"capture"),run=f"{RUN}_{i//10:02d}_capture")
            for i in range(0,COUNT,10)]


def design():
    paths=inputs()+["runs/v055i_screen/schedule.json","logs/v055f_selection.json",
          "src/test_feedback72.py","src/probe72.py","src/launch72.sh","src/plan66.py"]
    return campaign(RUN,paths,dict(unit={},pilot={},fit={},evaluate={"captures":COUNT},verify={}),
          "Capture new independent sort_blocks prefixes for the matched preregistered Fwd contrasts",
          criterion="Every preassigned root has a complete 20-step capture and matching seed. No score filtering.",
          hypothesis="Confirm joint latent and object forward supervision under Hand25 with fixed progress",
          primary="bridge",family=["Fwd-I00","Fwd-BC"],groups=MODELS,training=SEEDS,
          alpha=.05,selection=SELECTION,layouts=LAYOUTS,panels=batches(),
          scope="Prefix acquisition. No optimization, no evaluation score, no recovery. No old roots.")


def inspect():
    import numpy as np
    table={}
    for j in batches():
        assert finished(j)
        d=ROOT/"runs"/j["run"]
        with np.load(d/"state.npz") as z:
            for k in ("arm","objects","commands","request"):
                assert z[k].shape[:2]==(20,10) and np.isfinite(z[k]).all()
        table[j["run"]]={k:digest(d/k) for k in ("fork.npz","state.npz","config.json","tx62.npz")}
    return table


def execute(stage,plan):
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_feedback72"]],False)
        return dict(tests=True)
    if stage=="pilot":
        old=sum(load(ROOT/"logs/v055c_design.json")["seeds"].values(),[])
        old+=sum(load(ROOT/"logs/v055f_selection.json")["planned"],[])
        old+=sum([j["seeds"] for j in load(ROOT/"runs/v055i_screen/schedule.json")],[])
        assert len(set(LAYOUTS))==COUNT and not set(old)&set(LAYOUTS)
        return dict(disjoint=len(set(old)),pilot="validated v055i pilot",unique=COUNT)
    if stage=="fit":
        OUT.mkdir()
        save(OUT/"schedule.json",batches())
        return dict(updates=0,schedule=digest(OUT/"schedule.json"))
    assert load(OUT/"schedule.json")==batches()
    if stage=="evaluate":
        run_many([["bash","src/launch72.sh",str(rank),RUN] for rank in range(min(4,len(batches())))])
    else:
        assert stage=="verify"
    return dict(prefix=inspect(),roots=LAYOUTS)
