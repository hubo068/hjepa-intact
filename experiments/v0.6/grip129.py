"""CPU-only calibration regression. The executed MT128 interface stays frozen."""
from pathlib import Path
import json
import numpy as np


def convert(pose,anchor,dest,domain):
    """Bidirectional candidate interface. Extrapolated gripper values must be reported."""
    from adapter66 import retarget,REAL,SIM
    if domain not in ("real","sim"):
        raise ValueError("Source domain required")
    src=np.asarray(pose)
    if src.shape[-1]!=14 or not np.isfinite(src).all():
        raise ValueError("Invalid wrist input")
    bounds=REAL if domain=="real" else SIM
    g=src[...,[6,13]]
    outside=(g<bounds[0])|(g>bounds[-1])
    return retarget(src,anchor,dest,inverse=domain=="sim"),outside


def compare(raw,now,observed):
    import calibrate65 as c
    from adapter66 import SIM,map_grip
    assert raw.shape==observed.shape==(114,10,5,14) and now.shape==(114,10,14)
    real=raw[...,c.JAWS]
    plan=np.zeros_like(raw,dtype=float)
    plan[...,c.JAWS]=map_grip(real)
    new=c.resample_plan(now,plan,20,30,5)[...,c.JAWS]
    plan[...,c.JAWS]=c.jaw_value(c.closure(real,"real"))
    old=c.resample_plan(now,plan,20,30,5)[...,c.JAWS]
    np.testing.assert_allclose(old,observed[...,c.JAWS],atol=1e-7,rtol=0)
    def violations(x):
        return int(((x<SIM[0])|(x>SIM[-1])).sum())
    return dict(total=int(old.size),before=violations(old),after=violations(new),
                below=int((old<0).sum()),median=float(np.median(old)),new_median=float(np.median(new)))


def evaluate():
    from protocol121 import ROOT,digest,artifact,MDEV,MPAIR
    counts={}
    for name in (MDEV,MPAIR):
        for panel in artifact(name,"verify")["records"]:
            j=panel["job"]
            d=ROOT/"runs"/j
            for k in ("state.npz","network.npz"):
                assert digest(d/k)==panel["source"][k]
            with np.load(d/"state.npz") as s,np.load(d/"network.npz") as z:
                counts[j]=compare(z["raw20"],s["arm"][19:-1:5],z["sim30"])
    return dict(records=counts,source=digest(Path(__file__)))


if __name__=="__main__":
    print(json.dumps(evaluate(),allow_nan=False,separators=(",",":")))
