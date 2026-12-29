"""Geometry diagnostics on both wrists. TCP spacing is not a contact sensor."""
from pathlib import Path
import json
import sys
import numpy as np

from study60 import D,L,STEM,digest,save
from crossplan60 import SOURCE,TAG
from measure57 import _tcp,xyz,sustained
from pick51 import project
from labels60 import read


def gap(a):
    return np.linalg.norm(_tcp(a[:,:7])-_tcp(a[:,7:]),axis=1)*1000


def spacing():
    results=[]
    for item in read(L/(STEM+"_eval.json"))["jobs"]:
        d=D/item["name"]
        with np.load(d/"state.npz") as z:arm,cmd=z["arm"],z["commands"]
        for i,seed in enumerate(item["job"]["seeds"]):
            actual=gap(arm[:,i])
            requested=gap(cmd[:,i])
            assert requested[20:].min()>=104.99
            results.append(dict(method=item["job"]["method"],seed=seed,actual=float(actual.min()),
                low=int((actual<105).sum()),closest=int(actual.argmin()+1),cmd=float(requested.min())))
    return results


def assess(data,history,names,t=295):
    actual=gap(data["arm"][:,0])
    cmd=gap(data["commands"][:,0])
    assert cmd.min()>104.99
    arm=data["arm"][:,0]
    out=dict(first=int(t+1+np.argmin(actual)),actual_min=float(actual.min()),cmd_min=float(cmd.min()),
             entry_min=float(actual[:55].min()),handoff_min=float(actual[55:125].min()),
             steps_under_105=int((actual<105).sum()))
    for c,col in enumerate(("yellow","green")):
        index=names.index(col+"_brick")
        block=data["objects"][:,0,index]
        z0=xyz(history["objects"][19:20,0,index],.02)[0,2]
        hand=arm[:,7*c:7*c+7]
        center=xyz(block,.02)
        held=(np.linalg.norm(center-_tcp(hand),axis=1)<.04)&(center[:,2]-z0>=.02)
        out[col+"_held_steps"]=int(np.sum(held))
        out[col+"_lift"]=bool(sustained(held[:(365 if c==0 else 415)-t],15))
        if c==0:out["yellow_carry"]=bool(sustained(held[365-t:390-t],15))
    return out


def run(out):
    source=D/SOURCE
    names=read(source/"config.json")["objects"]
    with np.load(source/"state.npz") as z:
        h={k:z[k] for k in ("objects","commands","request","arm")}
    result=dict(history=assess({k:v[295:420] for k,v in h.items()},h,names),replays=[],spacing=spacing())
    for g in (0,1):
        run=f"{TAG}{g}_00_sort"
        d=D/run
        assert (L/(run+".exit")).read_text().strip()=="0"
        cfg=read(d/"config.json")
        assert cfg["job"]["sha"]==digest(source/"state.npz")
        for mode in cfg["job"]["order"]:
            with np.load(d/(mode+"_roll.npz")) as z:
                data={k:z[k] for k in h}
            assert len(data["arm"])==125
            np.testing.assert_allclose(data["request"][:,1:],h["request"][295:420,1:],atol=1.e-8)
            last=h["commands"][294,0]
            for k in range(0,125,5):
                expected,_=project(last,data["request"][k:k+5,0])
                np.testing.assert_allclose(data["commands"][k:k+5,0],expected,rtol=0,atol=1.e-9)
                last=expected[-1]
            row=dict(gpu=g,mode=mode,**assess(data,h,names))
            print(g,mode,round(row["actual_min"],1),row["steps_under_105"],
                  row["yellow_lift"],row["yellow_carry"],row["green_lift"])
            result["replays"].append(row)
    save(out/"crossing.json",result)


if __name__=="__main__":run(Path(sys.argv[1]))
