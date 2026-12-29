"""Aligned five-control windows. Run `python -B src/windows62.py` after triplet62.audit.

build() writes NumPy caches only. load(part, task) -> (data, norm).
Each data field is indexed by window; (task, ep) identifies a root track.
Only INPUTS belong in an actor forward pass. Raw positions are metres,
angles radians in the demonstration frame. R1 stores absolute fields in this
frame. R2 subtracts the packet origin and uses log(R0.T Rk), not world rotation.
Recorded past actions are a proxy, not evidence of issued robot commands.
 norm contains 14-vectors sm/ss (state), am/astd (actions).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import triplet62 as T
from triplet62 import TASKS, require

INPUTS = ("dino","state","history","task","prev_action","tracking",
          "dino_seq","state_seq","time_seq","camera_time_seq","valid_seq")
TARGETS = ("action","future_dino","future_state","long_dino","long_state","long_valid")
SCORES = ("s0","g0","raw")
FIELDS = ("task","ep","t","dino_seq","state_seq","time_seq","camera_time_seq","valid_seq",
          "history","prev_action","raw","future_dino","future_state","long_dino","long_state","long_valid")
NORM = ("sm","ss","am","astd")
V01 = Path("artifacts/v01/norm.json")
VERSION = 2


def _quat(euler):
    # Extrinsic xyz: Rz(yaw) Ry(pitch) Rx(roll). Scalar-first quaternions.
    x, y, z = np.moveaxis(euler, -1, 0) * .5
    a,b,c = np.cos(x),np.cos(y),np.cos(z)
    i,j,k = np.sin(x),np.sin(y),np.sin(z)
    return np.stack((a*b*c+i*j*k, i*b*c-a*j*k, a*j*c+i*b*k, a*b*k-i*j*c), -1)


def _mul(q, r):
    a, b, x, y = q[..., :1], r[..., :1], q[..., 1:], r[..., 1:]
    return np.concatenate((a*b-(x*y).sum(-1,keepdims=True), a*y+b*x+np.cross(x,y)), -1)


def _euler(q):
    w,x,y,z = np.moveaxis(q, -1, 0)
    a,b = 2*(w*z+x*y), 1-2*(y*y+z*z)
    cp = np.hypot(a,b)
    roll = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    # At gimbal lock choose zero yaw and preserve the actual rotation.
    roll = np.where(cp < 1.e-8, np.arctan2(2*(w*x-y*z),1-2*(x*x+z*z)), roll)
    return np.stack((roll, np.arctan2(2*(w*y-z*x), cp),
                     np.where(cp < 1.e-8, 0., np.arctan2(a,b))), -1)


def _pair(s0, x):
    s0, x = np.asarray(s0,float), np.asarray(x,float)
    require(s0.shape[-1:] == x.shape[-1:] == (14,) and
            np.isfinite(s0).all() and np.isfinite(x).all(), "expected finite 14-D poses")
    while s0.ndim < x.ndim:
        s0 = np.expand_dims(s0, -2)
    return np.broadcast_to(s0, x.shape).reshape(*x.shape[:-1],2,7), x.reshape(*x.shape[:-1],2,7)


def encode(s0, poses, rep='R2'):
    """R2 uses demonstration XYZ deltas, local orientation and absolute jaws."""
    require(rep in ("R1","R2"),"representation")
    ref, p = _pair(s0, poses)
    if rep == "R1": return p.reshape(np.shape(poses)).copy()
    q = _mul(_quat(ref[...,3:6])*[1.,-1.,-1.,-1.], _quat(p[...,3:6]))
    q = np.where(q[...,:1]<0, -q, q)
    n = np.linalg.norm(q[...,1:],axis=-1,keepdims=True)
    angle = 2*np.arctan2(n,q[...,:1])
    scale = np.divide(angle,n,out=np.full_like(n,2.),where=n>1.e-12)
    out = np.concatenate((p[...,:3]-ref[...,:3],q[...,1:]*scale,p[...,6:]),-1)
    return out.reshape(np.shape(poses))


def decode(s0, relative, rep='R2'):
    """Inverse for unstandardized actions. Euler triples may differ by convention."""
    ref, v = _pair(s0, relative)
    require(rep in ('R1','R2'),'representation')
    if rep == 'R1': return v.reshape(np.shape(relative)).copy()
    r = v[...,3:6]
    half = .5*np.linalg.norm(r,axis=-1,keepdims=True)
    dq = np.concatenate((np.cos(half), .5*np.sinc(half/np.pi)*r),-1)
    euler = _euler(_mul(_quat(ref[...,3:6]),dq))
    return np.concatenate((ref[...,:3]+v[...,:3],euler,v[...,6:]),-1).reshape(np.shape(relative))


def task_id(task):
    if isinstance(task,str) and task in TASKS:
        return TASKS.index(task)
    require(type(task) is int or isinstance(task,np.integer), "invalid task")
    require(0 <= task < len(TASKS), "unknown task")
    return int(task)


def windows(task, ep, x):
    """Slice raw, unscaled fields from a single checked root track."""
    s,a,d,valid,ts,pts = (np.asarray(x[k]) for k in
                          ("state","action","dino","action_valid","timestamp","camera_time"))
    n = len(s)
    require(s.shape == a.shape == (n,56) and d.shape == (n,3,384)
            and valid.shape == ts.shape == (n,) and valid.dtype == np.bool_
            and pts.shape == (n,3), "trajectory schema")
    t = np.arange(5,n-5,5,dtype=np.int64)
    ix = t[:,None]+np.arange(5)
    seq = ix-4
    clock_ok = ((np.abs(ts-np.arange(n)/20.)<=1.e-5) &
                (np.abs(pts-ts[:,None])<=1.e-5).all(1))
    require(valid[ix].all() and valid[ix-5].all() and clock_ok.all(), "invalid frame or action")
    far = np.minimum(t+20,n-1)
    return dict(task=np.full(len(t),task_id(task),np.int64),ep=np.full(len(t),ep,np.int64),t=t,
                dino_seq=d[seq],state_seq=s[seq,:14],time_seq=ts[seq],camera_time_seq=pts[seq],
                valid_seq=clock_ok[seq],history=s[ix-5,:14],prev_action=a[ix-5,:14],
                raw=a[ix,:14],future_dino=d[t+5],future_state=s[t+5,:14],
                long_dino=d[far],long_state=s[far,:14],long_valid=t+20<n)


def _manifest(part):
    require(part in ("dev","val"), "sealed partition")
    meta = T.read(T.CACHE/"complete.json")
    rows = [r for r in meta["rows"] if r["part"] == part]
    require(meta["split_sha"] == T.sha(T.CACHE/"split.json") and meta["fps"] == 20
            and tuple(meta["views"]) == T.VIEWS, "manifest mismatch")
    require([(r["task"],r["ep"]) for r in rows] == list(T.records(part))
            and len({(r["task"],r["ep"]) for r in rows}) == len(rows), "root track mismatch")
    body = json.dumps([VERSION,part,meta["backbone"],rows],sort_keys=True)
    return rows, hashlib.sha256(body.encode()).hexdigest()


def _path(part):
    return T.CACHE/"windows62"/(part+".npz")


def _moments(a):
    a = np.asarray(a,np.float64).reshape(-1,14)
    return a.mean(0).astype(np.float32), np.maximum(a.std(0),1.e-5).astype(np.float32)


def build(part=None):
    """Explicit preprocessing only. dev and val are independently materialized."""
    counts = {}
    for p in (("dev","val") if part is None else (part,)):
        rows, stamp = _manifest(p)
        chunks,shift = [],[]
        for r in rows:
            key = r["task"],r["ep"]
            raw,vis = T.paths(*key)
            require(T.sha(raw)==r["raw"] and T.sha(vis)==r["visual"], ("cache changed",key))
            x = T.load(*key)
            require(len(x["state"])==r["n"], ("length",key))
            chunks.append(windows(*key,x))
            # Audit the recorded proxy independently, never substitute measured targets.
            shift.append(np.max(np.abs(x['action'][:-1,:14]-x['state'][1:,:14]),axis=0))
        data = {k:np.concatenate([v[k] for v in chunks]) for k in FIELDS}
        counts[p] = {name:int((data["task"]==i).sum()) for i,name in enumerate(TASKS)}
        require(min(counts[p].values()) > 0, "task without windows")
        if p == "dev":
            data["am"],data["astd"] = _moments(encode(data["state_seq"][:,-1],data["raw"]))
        T.write(_path(p),dict(stamp=stamp,shift_max_by_track=np.asarray(shift),**data))
    return counts


def _read(part, keys):
    rows,stamp = _manifest(part)
    with np.load(_path(part),allow_pickle=False) as z:
        require(str(z["stamp"]) == stamp, ("stale window cache",part))
        data = {k:z[k] for k in keys}
    if "t" in data:
        i = 0
        for r in rows:
            t = np.arange(5,r["n"]-5,5)
            sl = slice(i,i+len(t))
            require(np.array_equal(data["t"][sl],t) and (data["ep"][sl]==r["ep"]).all()
                    and (data["task"][sl]==task_id(r["task"])).all(), "window order")
            i += len(t)
        require(all(len(data[k]) == i for k in FIELDS), "window count")
    return data


def load(part="dev",task=None,rep="R2"):
    """Return (NumPy data, norm). All tasks share the same constants per rep."""
    require(part in ("dev","val") and rep in ("R1","R2"), "bad partition or representation")
    data = _read(part,FIELDS)
    legacy = T.read(V01)
    def pair(field):
        return [np.asarray(legacy[field][k][:14],np.float32) for k in ("mean","std")]
    sm,ss = pair("state")
    if rep == "R1":
        am,astd = pair("action")
    else:
        stats = _read("dev",("am","astd"))
        am,astd = stats["am"],stats["astd"]
    norm = dict(sm=sm,ss=ss,am=am,astd=astd,rep=rep)
    require(all(norm[k].shape==(14,) and np.isfinite(norm[k]).all() for k in NORM)
            and (ss>0).all() and (astd>0).all(), "invalid training constants")
    if task is not None:
        take = data["task"] == task_id(task)
        data = {k:v[take] for k,v in data.items()}
    for k in FIELDS:
        if data[k].dtype.kind == "f":
            data[k] = np.asarray(data[k],dtype=np.float32)
            require(np.isfinite(data[k]).all(), ("non-finite",k))
    data["dino"] = data["dino_seq"][:,-1]
    s0 = data["s0"] = data["state_seq"][:,-1].copy()
    data["g0"] = s0[:,[6,13]].copy()
    def normalized(x):
        return ((encode(s0,x,rep)-am)/astd).astype(np.float32)
    data["history"] = normalized(data["history"])
    data["prev_action"] = normalized(data["prev_action"])
    # Compare each recorded previous action to its next measured state.
    data["tracking"] = data["prev_action"]-normalized(data["state_seq"])
    data["action"] = normalized(data["raw"])
    for k in ("state_seq","future_state","long_state"):
        data[k] = (data[k]-sm)/ss
    data["state"] = data["state_seq"][:,-1]
    return data,norm


class Dataset:
    """NumPy indexing by integer, slice or batch of indices. No Torch import."""

    def __init__(self, part="dev",task=None,rep="R2"):
        self.data,self.norm = load(part,task,rep)

    def __len__(self):
        return len(self.data["t"])

    def __getitem__(self,index):
        return {k:v[index] for k,v in self.data.items()}


if __name__ == "__main__":
    print(json.dumps(build()))
