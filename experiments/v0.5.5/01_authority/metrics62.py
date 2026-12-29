"""Offline scores only. Never use expert subset masks to choose a prediction.

scores(data, norm, pred) returns one dict per (integer task ID, episode).
n counts windows. moving_n, idle_n and jaw_change_n count hand-windows.
Each subset uses the maximum expert change from t across the five steps.
moving_mm and jaw_change are five-step errors, while idle_mm is predicted
drift from t. Jaw values are in the source gripper units. Empty means are None.
"""
import numpy as np

from windows62 import TASKS, decode, encode, require

MOVING_M = .010
IDLE_M = .002
JAW_CHANGE = .5  # Same raw activity scale as V0.1 replay.grip_events.


def _scale(norm):
    mean, sd = (np.asarray(norm[k], float) for k in ("am","astd"))
    require(mean.shape == sd.shape == (14,) and (sd > 0).all()
            and np.isfinite(mean).all() and np.isfinite(sd).all(), "invalid action constants")
    return mean,sd


def hold(data,norm):
    """Repeat both measured poses and jaws at t. Uses no future data."""
    start = np.asarray(data["s0"])
    require(start.ndim == 2 and start.shape[1] == 14 and np.isfinite(start).all(), "start state")
    mean,sd = _scale(norm)
    raw = encode(start,np.repeat(start[:,None,:],5,axis=1),norm.get("rep","R2"))
    return ((raw-mean)/sd).astype(np.float32)


def _mean(x):
    return float(x.mean()) if x.size else None


def scores(data,norm,pred):
    """pred is [N,5,14] in windows62 standardized action coordinates."""
    task,ep,start,truth = (np.asarray(data[k]) for k in ("task","ep","s0","raw"))
    n = len(task)
    require(task.shape == ep.shape == (n,) and task.dtype.kind in "iu" and ep.dtype.kind in "iu"
            and ((task>=0)&(task<len(TASKS))).all() and (ep>=0).all(), "root IDs")
    pred = np.asarray(pred,float)
    require(truth.shape == pred.shape == (n,5,14) and start.shape == (n,14), "window shape")
    mean,sd = _scale(norm)
    relative = pred*sd + mean
    future = decode(start,relative,norm.get('rep','R2'))
    # The norm of the principal log(Rtrue.T Rpred) is the shortest SO(3) angle.
    diff = encode(truth,future).reshape(n,5,2,7)
    error = np.linalg.norm(diff[...,:3],axis=-1)*1000.
    angle = np.rad2deg(np.linalg.norm(diff[...,3:6],axis=-1))
    drift = np.linalg.norm((future-start[:,None,:]).reshape(n,5,2,7)[...,:3],axis=-1)*1000.
    raw = truth.reshape(n,5,2,7)
    jaws = np.abs(diff[...,6]-raw[...,6])
    change = raw-start.reshape(n,1,2,7)
    peak = np.linalg.norm(change[...,:3],axis=-1).max(axis=1)
    grip = np.abs(change[...,6]).max(axis=1) >= JAW_CHANGE
    result = []
    for task_id,episode in np.unique(np.column_stack((task,ep)),axis=0):
        mask = (task==task_id)&(ep==episode)
        active = peak[mask] >= MOVING_M
        idle = peak[mask] <= IDLE_M
        changing = grip[mask]
        xyz = error[mask]
        jaw = jaws[mask]
        result.append(dict(task=int(task_id),ep=int(episode),n=int(mask.sum()),
            xyz_mm=_mean(xyz),end_mm=_mean(xyz[:,-1]),angle_deg=_mean(angle[mask]),jaw=_mean(jaw),
            moving_n=int(active.sum()),moving_mm=_mean(xyz.transpose(0,2,1)[active]),
            idle_n=int(idle.sum()),idle_mm=_mean(drift[mask].transpose(0,2,1)[idle]),
            jaw_change_n=int(changing.sum()),jaw_change=_mean(jaw.transpose(0,2,1)[changing])))
    return result
