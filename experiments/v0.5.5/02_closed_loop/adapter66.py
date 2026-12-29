"""Piecewise, reversible calibration of real gripper readings into sim commands.

Separate from the frozen sim-only policy. No robot or simulator commands are
executed by this check. The domains' action labels have different semantics.
"""
import json
from pathlib import Path
import numpy as np

import calibrate65 as C
import triplet62 as T
from sensor65 import tcp, wrist
from baseline62 import save

# Outer knots cover outward-rounded training range, middle knots represent the
# wrist-image checked grasp and preceding peak. Outside values must be flagged.
REAL=np.array([-.2,1.52,2.8,5.0])
SIM=np.array([0.,1.90,4.50,5.717175])


def map_grip(x, inverse=False):
    x=np.asarray(x,float)
    source,dest=(SIM,REAL) if inverse else (REAL,SIM)
    j=np.searchsorted(source[1:-1],x)
    # Extrapolate for error analysis. Never silently clip a sensor fault.
    return dest[j]+(x-source[j])*(dest[j+1]-dest[j])/(source[j+1]-source[j])


def retarget(pose, source_start, dest_start, inverse=False):
    y=C.transfer(pose,source_start,dest_start,
                 "sim" if inverse else "real","real" if inverse else "sim")
    y[...,C.JAWS]=map_grip(pose[...,C.JAWS],inverse)
    return y


def check(pose):
    p=tcp(pose).reshape(-1,2,7)
    xyz=p[...,:3]
    jaw=pose[...,C.JAWS]
    wrist_out=((xyz<[-.37,-.71,-.230])|(xyz>[.34,.19,.36])).any(-1)
    jaw_out=(jaw<0)|(jaw>5.717175)
    return wrist_out,jaw_out


def convert_plan(pose,real_home,sim_home):
    """Already clock-aligned commands only. Do not call on observations."""
    y=retarget(np.asarray(pose),real_home,sim_home)
    bad_xyz,bad_grip=check(y.reshape(-1,14))
    if bad_xyz.any() or bad_grip.any():
        raise ValueError("outside simulation workspace or gripper calibration")
    return y


def evaluate(part,home):
    split=T.split()[T.TASKS[0]][part]
    assert part in ("dev","val")
    assert set(split)<=set(T.read(T.OLD)["partitions"]["train" if part=="dev" else "val"])
    counts=np.zeros((3,2),int)
    worst=np.zeros(3)
    n=bad=tracks=0
    for ep in split:
        record=T.load(T.TASKS[0],ep,visual=False)
        s=record["state"][:,:14]
        a=record["action"][:-1,:14]
        np.testing.assert_array_equal(s[1:],a)
        length=len(a)*30//20//5*5
        x=C.resample_plan(s[0],a,steps=length)
        before=C.transfer(x,s[0],home)
        aligned=retarget(x,s[0],home)
        y=wrist(tcp(aligned))
        restored=retarget(y,home,s[0],inverse=True)
        worst=np.maximum(worst,C._max_error(x,restored))
        outside,jaw=check(aligned)
        _,old_jaw=check(before)
        counts+=np.stack([old_jaw,jaw,outside]).sum(1)
        reject=(outside|jaw).reshape(-1,5,2).any((1,2))
        n+=length
        bad+=int(reject.sum())
        tracks+=int(reject.any())
    assert np.all(worst<[1.e-3,1.e-3,1.e-5])
    return dict(tracks=len(split),steps=n,linear_jaw_out=counts[0].tolist(),
                piecewise_jaw_out=counts[1].tolist(),tcp_out=counts[2].tolist(),
                rejected_packets=bad,total_packets=n//5,affected_tracks=tracks,
                roundtrip_mm_deg_jaw=worst.tolist())


if __name__=="__main__":
    home=np.array(T.read(Path("runs/v055c_train00_capture/config.json"))["home"][0])
    results={p:evaluate(p,home) for p in ("dev","val")}
    print(results)
    save(Path("runs/v055c_adapter.json"),results)
