"""Post hoc table-height adjustment. Fit a vertical offset per arm using training roots only."""
import numpy as np
from pathlib import Path
import adapter66 as A
import calibrate65 as C
import triplet62 as T
from baseline62 import save
from sensor65 import tcp, wrist


def fit(home):
    native=[]
    sim=[]
    for name,s,a in C._real():
        native.append(tcp(A.retarget(a,np.zeros(14),home)).reshape(-1,2,7)[...,2].min(0))
    for i in range(7):
        with np.load(f"cache/v055c/train{i:02}.npz") as z:
            sim.extend(z["y"][z["valid"]].reshape(-1,570,2,7)[...,2].min(1))
    real=np.array(native)
    # Ignore tracks on which the hand did not approach the table.
    obs=[real[:,j][real[:,j]<-.18] for j in range(2)]
    ref=np.median(sim,axis=0)
    anchor=np.array([np.median(x) for x in obs])
    return dict(real_n=[len(x) for x in obs],sim_n=len(sim),real=anchor.tolist(),
                sim=ref.tolist(),offset=(ref-anchor).tolist(),home=home.tolist())


def shifted(cfg):
    h=np.array(cfg["home"],float)
    h[[2,9]]+=cfg["offset"]
    return h


def command(packet,cfg):
    return A.convert_plan(packet,np.zeros(14),shifted(cfg))


def run(split,cfg):
    assert split in ("dev","val")
    anchor=shifted(cfg)
    prior=np.zeros(2,int)
    below=np.zeros(2,int)
    outside=np.zeros(2,int)
    rejection=total=tracks=0
    worst=np.zeros(3)
    for ep in T.split()[T.TASKS[0]][split]:
        r=T.load(T.TASKS[0],ep,visual=False)
        s=r["state"][:,:14]
        a=r["action"][:-1,:14]
        np.testing.assert_array_equal(s[1:],a)
        x=C.resample_plan(s[0],a,steps=len(a)*30//20//5*5)
        nominal=A.retarget(x,np.zeros(14),cfg["home"])
        ret=A.retarget(x,np.zeros(14),anchor)
        prior+=A.check(nominal)[0].sum(0)
        xyz,jaw=A.check(ret)
        below+=(tcp(ret).reshape(-1,2,7)[...,2]<-.230).sum(0)
        outside+=xyz.sum(0)
        bad=(xyz|jaw).reshape(-1,5,2).any((1,2))
        tracks+=int(bad.any())
        rejection+=int(bad.sum())
        total+=len(bad)
        y=A.retarget(wrist(tcp(ret)),anchor,np.zeros(14),inverse=True)
        worst=np.maximum(worst,C._max_error(x,y))
        accepted=x.reshape(-1,5,14)[~bad]
        np.testing.assert_allclose(command(accepted,cfg),ret.reshape(-1,5,14)[~bad])
    return dict(packets=total,rejected=rejection,tracks_with_rejection=tracks,
                nominal_out=prior.tolist(),below=below.tolist(),out=outside.tolist(),
                roundtrip=worst.tolist())


if __name__=="__main__":
    h=np.array(T.read(Path("runs/v055c_train00_capture/config.json"))["home"][0])
    cfg=fit(h)
    out=dict(calibration=cfg,dev=run("dev",cfg),val=run("val",cfg))
    print(out)
    save(Path("runs/v055c_height.json"),out)
