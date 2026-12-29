"""Recompute command limits, kinematics and full release after the local detour."""
import sys
from pathlib import Path
import numpy as np

from detour60 import TAG, SOURCE
from study60 import D,L,digest,save
from labels60 import final,read
from crossreport60 import assess,gap,project
from interface57 import withdrawal


def run(out):
    data=[]
    source=D/SOURCE
    ref=read(source/"config.json")
    names=ref["objects"]
    with np.load(source/"state.npz") as ar:
        h={k:ar[k] for k in ("objects","commands","arm","request")}
    for g in (2,3):
        name=f"{TAG}{g}_00_sort"
        d=D/name
        assert (L/(name+".exit")).read_text().strip()=="0"
        assert read(d/"modifier.json")["sha"]==digest("src/detour60.py")
        cfg=read(d/"config.json")
        assert cfg["job"]["sha"]==digest(source/"state.npz")
        for mode in cfg["job"]["order"]:
            with np.load(d/(mode+"_roll.npz")) as z:
                a={k:z[k] for k in h}
            assert len(a["arm"])==295
            np.testing.assert_allclose(a["request"][:,1:],h["request"][295:,1:],atol=1.e-8)
            last=h["commands"][294,0]
            protected=0
            for k in range(0,295,5):
                pred,events=project(last,a["request"][k:k+5,0])
                np.testing.assert_allclose(pred,a["commands"][k:k+5,0],rtol=0,atol=1.e-9)
                protected+=sum("separation" in e for e in events)
                last=pred[-1]
            row=dict(gpu=g,mode=mode,protected=protected,**assess(a,h,names))
            arm=a["arm"][:,0]
            row["home"]=bool(withdrawal(arm,ref["home"][0],tolerance=.05)[-10:].all())
            for c,col in enumerate(("red","yellow","green")):
                block=a["objects"][:,0,names.index(col+"_brick")]
                paper=a["objects"][:,0,names.index(("pink","yellow","green")[c]+"_paper")]
                s=7*int(c!=1)
                row[col]=final(block,paper,arm[:,s:s+7])["passed"]
            row["complete"]=all(row[k] for k in ("red","yellow","green","home"))
            data.append(row)
            print(g,mode,round(row["actual_min"],2),row["first"],row["steps_under_105"],
                  row["yellow_lift"],row["yellow_carry"],row["green_lift"],
                  row["red"],row["yellow"],row["green"],row["home"])
    save(out/"detours.json",data)


if __name__=="__main__":run(Path(sys.argv[1]))
