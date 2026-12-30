"""Did the predicted state actually change the second physical command?"""
from pathlib import Path
import numpy as np


def _different(a,b):
    return bool(np.max(np.abs(a-b))>1.e-6)


def evidence(jobs):
    """Describe packet two only. Never exclude a row from the primary comparison."""
    parts={(j["policy"],j["training"],j["panel"]):j for j in jobs}
    out=[]
    for j in jobs:
        if j["policy"]!="Direct2":
            continue
        k=parts["Copy2",j["training"],j["panel"]]
        assert j["weights"]==k["weights"] and j["anchor"]==k["anchor"] and j["seeds"]==k["seeds"]
        def load(job):
            d=Path("runs")/job["run"]
            with np.load(d/"deployed.npz") as z,np.load(d/"decisions.npz") as t:
                return dict(plan=t["plan"][:,0],**{f:z[f][:,:2] for f in
                    ("views","robot","prev","goals","ids","skills","sent","raw","affine")})
        a,b=load(j),load(k)
        for i,seed in enumerate(j["seeds"]):
            exact=all(np.array_equal(a[f][i,0],b[f][i,0]) for f in
                      ("views","robot","prev","goals","ids","skills"))
            if exact:
                np.testing.assert_allclose(a["plan"][i,0],b["plan"][i,0],rtol=1.e-5,atol=1.e-6)
            dy=a["sent"][i,1]-b["sent"][i,1]
            out.append(dict(seed=seed,training=j["training"],same_inputs=exact,
              first_equal=not _different(a["sent"][i,0],b["sent"][i,0]),
              second_plan=_different(a["plan"][i,1],b["plan"][i,1]),
              second_base=_different(a["affine"][i,1],b["affine"][i,1]),
              second_raw=_different(a["raw"][i,1],b["raw"][i,1]),
              second_sent=_different(a["sent"][i,1],b["sent"][i,1]),
              second_fifth=_different(a["sent"][i,1,4],b["sent"][i,1,4]),
              second_wrist_mm=float(np.linalg.norm(dy.reshape(5,2,7)[...,:3],axis=-1).mean()*1000)))
    assert len(out)==len(set((v["training"],v["seed"]) for v in out))==40
    return out
