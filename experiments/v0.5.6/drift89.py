"""Read-only post hoc localization of drift on the development traces."""
from pathlib import Path
import json
import numpy as np
from science_checks import digest,load

RUN="v056_control85"


def trace(r):
    d=Path("runs")/r["job"]
    for f in ("deployed.npz","state.npz","config.json"):
        assert digest(d/f)==r["source"][f]
    x={}
    with np.load(d/"deployed.npz") as a,np.load(d/"state.npz") as b:
        for k in ("robot","views","raw","goals","sent","ids"):
            x[k]=a[k]
        for k in ("arm","objects","commands"):
            x[k]=b[k].swapaxes(0,1)
    x["red"]=x["objects"][:,:,load(d/"config.json")["objects"].index("red_brick")]
    return x


def first(a,b):
    diff=np.abs(a.astype(float)-b.astype(float))
    return [int(v[0]+1) if len(v) else None for v in
            [np.flatnonzero(t) for t in (diff.reshape(len(a),len(a[0]),-1)>0).any(-1)]]


def generate():
    from sensor65 import tcp
    from motion64 import xyz
    root=Path("runs/research")/RUN
    s=load(root/"state.json")
    assert s["status"]=="done"
    a=s["accepted"]["verify"]
    src=root/a["path"]/"out/result.json"
    assert digest(src)==a["hashes"]["result.json"]
    r=load(src)["result"]
    rec=r["records"]
    pairs={}
    for key,val in r["prefix"].items():
        left,right=(trace(rec[g]) for g in key.split("-"))
        dif={}
        for name in ("arm","objects","commands","robot","views","raw","sent","goals"):
            size=val["step"] if name in ("arm","objects","commands") else (val["step"]-20)//5
            dif[name]=first(left[name][:,:size],right[name][:,:size])
        pairs[key]=dif
    red={}
    for group in ("Ref25","Command","Hand","Event25","Event0","I00Event","BCEvent","PriorEvent","Center"):
        t=trace(rec[group])
        assert np.all(t["ids"][:,:13,1]>0)
        block=xyz(t["red"].reshape(-1,t["red"].shape[-1]),.020).reshape(10,590,3)[:,:,:2]
        hand=tcp(t["arm"][:,:,7:])[:,:,:2]
        distance=np.linalg.norm(hand-block,axis=-1)*1000
        steps=[20,35,50,65,80,85]
        red[group]={str(k):distance[:,k-1].tolist() for k in steps}
    return dict(source=digest(src),script=digest(__file__),first=pairs,red=red)


if __name__=="__main__":
    print(json.dumps(generate(),sort_keys=True,allow_nan=False))
