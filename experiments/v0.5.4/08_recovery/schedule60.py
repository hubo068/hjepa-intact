"""Fixed six-way evaluation schedule; four independent batches per method."""
import sys
from pathlib import Path
from study60 import METHODS, NEW, D, L, STEM, name, spec, publish, digest, json


def schedule(first=7):
    rows=[]
    for k in range(len(METHODS)):
        for b in range(4):
            g=(b+k)%4
            m=METHODS[(k+b*2)%len(METHODS)]
            rows.append((g,first+k,b,m))
    assert len(set((b,m) for _,_,b,m in rows))==24
    return rows


def submit():
    design=json.loads((L/(STEM+"_design.json")).read_text())
    assert design["methods"]==METHODS and design["fresh"]==NEW
    jobs=[]
    for g,k,b,m in schedule():
        anchor=name(b,2,"capture")
        args={}
        if m in ("obs","intact"):
            p=Path("weights")/STEM/(m+".npz")
            args.update(weight=str(p),value_sha=digest(p))
        j=spec(anchor,"eval",split="fresh",method=m,**args)
        assert j["seeds"]==NEW[10*b:10*b+10]
        jobs.append((g,k,j))
    publish("eval",jobs)
    # Once all six policies finish, replay the first observed alert per off
    # layout as a separate held-out, single-object three-way intervention.


if __name__=="__main__":submit()
