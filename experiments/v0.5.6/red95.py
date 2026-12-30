"""Read-only, post hoc localization on the first assigned object. No model selection."""
import json
from pathlib import Path

import numpy as np
from science_checks import digest,load
from trace87 import inspect

RUN="v056_pair93"
TIMES=(20,35,50,65,75,85,105,135)


def extract(record,starts):
    from sensor65 import tcp
    from motion64 import xyz
    d=Path("runs")/record["job"]
    trace=inspect(d,record,starts)
    assert not any(trace["first"].values())
    rows=[r for r in trace["rows"] if r["color"]=="red"]
    assert len(rows)==10
    names=load(d/"config.json")["objects"]
    with np.load(d/"state.npz") as z, np.load(d/"deployed.npz") as dec:
        obj=z["objects"][:,:,names.index("red_brick")].swapaxes(0,1)
        center=xyz(obj.reshape(-1,obj.shape[-1]),.02).reshape(10,590,3)
        hand=tcp(z["arm"][:,:,7:].swapaxes(0,1))
        issued=tcp(z["commands"][:,:,7:].swapaxes(0,1))
        base=dec["affine"].reshape(10,570,14)[:,:,7:]
        raw=dec["raw"].reshape(10,570,14)[:,:,7:]
    for i,r in enumerate(rows):
        ticks={}
        for t in TIMES:
            h=hand[i,t-1]
            block=center[i,t-1]
            def xy(v):
                return float(1000*np.linalg.norm(v[:2]))
            b=dict(miss=xy(h[:3]-block),dz=float(1000*(h[2]-block[2])),grip=float(h[6]),
                   height=float((block[2]-center[i,19,2])*1000))
            if t>20:
                q=t-21
                p=raw[i,q]
                u=issued[i,t-1]
                b.update(ref=xy(base[i,q,:3]-block),actor=xy(p[:3]-block),safety=xy(u-p),
                         tracking=xy(h-u),raw_grip=float(p[6]),sent_grip=float(u[6]))
            ticks[str(t)]=b
        r["ticks"]=ticks
        r["closest"]=float(np.linalg.norm(hand[i,20:135,:3]-center[i,20:135],axis=1).min()*1000)
    return rows


def diagnostic():
    work=Path("runs/research")/RUN
    state=load(work/"state.json")
    assert state["status"]=="done" and state["plan_sha256"]==digest(work/"plan.json")
    ref=state["accepted"]["verify"]
    path=work/ref["path"]/"out/result.json"
    assert ref["hashes"]["result.json"]==digest(path)
    starts={}
    rows=[row for r in load(path)["result"]["records"] for row in extract(r,starts)]
    assert len(rows)==480
    return dict(task=RUN,plan=state["plan_sha256"],source=digest(path),script=digest(__file__),
                inspect=digest(Path(__file__).with_name("trace87.py")),rows=rows)


if __name__=="__main__":
    print(json.dumps(diagnostic(),sort_keys=True,allow_nan=False,separators=(",",":")))
