"""Post hoc failure localization. Read only, no change to scores or policies."""
from pathlib import Path
import sys
import json
import numpy as np
from science_delivery import load,digest

COLORS=("red","yellow","green")
TASKS=("v056_confirm82","v056_control85","v056_expand89")


def rising(jaw,lo,hi):
    # First *measured* closure in the nominal allocation. May be unrelated
    # to an actual grasp. Preserve earlier closure and never-closed cases.
    closed=jaw<3.2
    on=np.flatnonzero(~closed[lo-1:hi-1]&closed[lo:hi])
    return int(lo+on[0]) if len(on) else None


def inspect(d,record,ref):
    from motion64 import xyz
    from sensor65 import tcp
    assert d.name==record["job"]
    for f in ["config.json","deployed.npz","state.npz"]:
        assert digest(d/f)==record["source"][f]
    names=load(d/"config.json")["objects"]
    with np.load(d/"state.npz") as z,np.load(d/"deployed.npz") as k:
        pose=z["arm"].swapaxes(0,1).reshape(10,590,2,7)
        blocks=z["objects"].swapaxes(0,1)
        feedback=tcp(pose)
        sent=tcp(z["commands"].swapaxes(0,1).reshape(10,590,2,7))
        goals,ids=k["goals"],k["ids"]
        actor=k["raw"].reshape(10,570,2,7)
        residual=actor-k["affine"].reshape(actor.shape)
        fields=("robot","prev","views","goals","ids","skills")
        first={f:k[f][:,0].astype(float) for f in fields}
    baseline=ref.setdefault(load(d/"config.json")["job"]["anchor"],first)
    delta={f:float(np.abs(first[f]-baseline[f]).max()) for f in fields}
    def mm(x):
        return np.linalg.norm(x[...,:2],axis=-1)*1000.
    idle=np.repeat(ids==0,5,axis=1)
    idle_xyz=(np.linalg.norm(residual[...,:3],axis=-1)*1000.)[idle]
    rows=[]
    for c,color in enumerate(COLORS):
        a=int(c!=1)
        center=xyz(blocks[:,:,names.index(color+"_brick")].reshape(-1,blocks.shape[-1]),.020).reshape(10,590,3)
        lo=20+140*c
        for i,r in enumerate(record["rows"]):
            p=r["pieces"][color]
            x=dict(color=color,group=r["group"],training=r["training"],seed=r["seed"],
                   target=bool(r["targets"][c]),event=p["event"],passed=p["passed"],empty=p["empty"])
            rows.append(x)
            t=rising(pose[i,:,a,6],lo,lo+270)
            x["crossing"]=None if t is None else t+1
            if t is None or not x["target"]:
                continue
            q=(t-20)//5
            assert (ids[i,q,a]-1)//54==c
            # Disjoint vectors, distances need not add. All locations in TCP XY.
            obj=center[i,t,:2]
            aim=goals[i,q,a,:2]
            pred=actor[i,t-20,a,:2]
            cmd=sent[i,t,a,:2]
            hand=feedback[i,t,a,:2]
            x.update(delay=t-lo+1,initial=float(mm(goals[i,28*c,a,:2]-center[i,lo-1,:2])),
                     stale=float(mm(aim-obj)),offset=float(mm(pred-aim)),guard=float(mm(cmd-pred)),
                     track=float(mm(hand-cmd)),miss=float(mm(hand-obj)),
                     vertical=float((feedback[i,t,a,2]-center[i,t,2])*1000))
    return dict(rows=rows,first=delta,idle_n=len(idle_xyz),idle_mm=float(idle_xyz.mean()))


def trace(task):
    assert __debug__ and task in TASKS
    work=Path("runs/research")/task
    s=load(work/"state.json")
    assert s["status"]=="done" and digest(work/"plan.json")==s["plan_sha256"]
    a=s["accepted"]["verify"]
    report=work/a["path"]/"out/result.json"
    assert digest(report)==a["hashes"]["result.json"]
    records=load(report)["result"]["records"]
    ref={}
    batches={r["job"]:inspect(Path("runs")/r["job"],r,ref) for r in
             (records.values() if isinstance(records,dict) else records)}
    assert len(batches)==dict(zip(TASKS,[30,20,75]))[task]
    images={}
    for anchor in ref:
        files=list(sorted((Path("runs")/anchor).glob("*.jpg")))
        assert len(files)==150
        images[anchor]={p.name:digest(p) for p in files}
    return dict(task=task,plan=s["plan_sha256"],source=digest(report),script=digest(__file__),
                captures=images,batches=batches)


if __name__=="__main__":
    print(json.dumps(trace(sys.argv[1]),sort_keys=True,allow_nan=False))
