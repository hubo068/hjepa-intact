"""Read-only MT128 replay. Scores are never available to the policy."""
from pathlib import Path

import numpy as np

import mt128live as live
from mt128live import require,T,m

N = live.N
H = live.PACKETS*5


def native_error(native, sent, base):
    from scipy.spatial.transform import Rotation
    a = native.reshape(H,N,2,8).astype(float)
    b = sent.reshape(H,N,2,7)
    error = a[...,:3]+base[:,:,None,:]-b[...,:3]
    pos = np.linalg.norm(error,axis=-1).max(axis=(0,2))*1000
    got = Rotation.from_quat(a[...,3:7].reshape(-1,4))
    want = Rotation.from_euler("xyz",b[...,3:6].reshape(-1,3))
    angle = np.rad2deg((got*want.inv()).magnitude()).reshape(H,N,2).max(axis=(0,2))
    jaw = np.abs(a[...,7]-b[...,6]).max(axis=(0,2))
    errors = np.column_stack([pos,angle,jaw])
    require((errors<[.01,.001,.00001]).all(),"native conversion")
    return errors


def actions(job, data, trace):
    import torch
    from pick51 import project
    path = Path(live.OUT)
    net = m.read_checkpoint(path,job["key"],job["training"],job["policy"],job["weights"])
    norm = live.read_norm(path,job["norm"])
    arm,cmd = data["arm"],data["commands"]
    require(arm.shape==cmd.shape==(H,N,14) and arm.dtype==np.float32,"arm layout")
    require(trace["views"].shape==(live.PACKETS,N,3,384) and trace["native"].shape==(H,N,16),
            "missing views or native")
    np.testing.assert_array_equal(cmd,trace["sent"])
    native = native_error(trace["native"],cmd,trace["base"])
    require(all(trace[k].shape==(live.PACKETS-4,N,5,14) for k in ("mu","raw20","sim20","sim30")),
            "actor shape")
    max_diff = 0.
    edits = np.zeros((N,5,14),int)
    err = (arm[20:]-cmd[20:]).reshape(H-20,N,2,7)
    with torch.inference_mode():
        for i,q in enumerate(range(4,live.PACKETS)):
            t = q*5
            x,s0,now = live.inputs(t,arm[:t],cmd[:t],trace["views"][:q+1],norm,job["task_id"])
            mu = net(**{k:torch.as_tensor(v) for k,v in x.items()})[0].numpy()
            gap = float(np.max(abs(mu-trace["mu"][i])))
            max_diff = max(max_diff,gap)
            np.testing.assert_allclose(mu,trace["mu"][i],atol=1e-4,rtol=1e-4)
            raw,plan,request = live.decode(trace["mu"][i],s0,now,norm)
            for k,v in zip(("raw20","sim20","sim30"),(raw,plan,request)):
                np.testing.assert_allclose(trace[k][i],v,atol=1e-7,rtol=0)
            # bench57 retains the armstate float32 buffer even after double warm commands.
            applied = np.stack([project(cmd[t-1,a].astype(np.float32),trace["sim30"][i,a])[0]
                                for a in range(N)])
            np.testing.assert_allclose(applied,cmd[t:t+5].transpose(1,0,2),atol=1e-7,rtol=0)
            edits += np.abs(trace["sim30"][i]-applied)>1e-6
    return native,edits,np.linalg.norm(err[...,:3],axis=-1).mean((0,2))*1000,max_diff


def buttons(forces,hit,withdraw):
    import interface57
    require(forces.shape==(H,3),"force sensors")
    recomputed = np.logical_or.accumulate(forces>1,axis=0).all(axis=1)
    result = interface57.score_buttons(forces,names=(0,1,2),timestamps=np.arange(1,H+1)/30,
                                       retracted=withdraw)
    require(result["success"] is None and result["contact_order_ok"] is None and
            result["official"]==bool(recomputed[-1]),"unexpected order or contact score")
    # A native mismatch is a measured sensor discrepancy, kept as such.
    return dict(contacts=result["contact_order"],repeats=result["repeats"],
                released=result["contact_released"],overlap=result["contact_overlap"],
                touched=int((forces>1).any(0).sum()),contact_all=bool(recomputed[-1]),
                native_agrees=bool(np.array_equal(hit,recomputed)),
                card=None,order_ok=None,triggered=None,strict=None,
                proxy=bool(result["official"] and result["contact_released"] and
                           not result["contact_overlap"] and not result["repeats"] and
                           withdraw[-10:].all()))


def fruits(arm,objects,hit,withdraw,meta):
    from scipy.spatial.transform import Rotation
    from score51 import _tcp
    from measure57 import sustained,xyz
    basket = meta["basket"] or "platform_pink"
    targets = meta["targets"] or ["apple","banana","pear"]
    require(basket in objects and len(set(targets))==len(targets)>0 and
            all(v in objects for v in targets) and "bread" in objects,"fruit object keys")
    box = objects[basket]
    hands = np.stack([_tcp(arm[:,7*a:7*a+7]) for a in range(2)],1)
    closed = arm[:,[6,13]]<3.2
    rot = Rotation.from_quat(box[:,3:7]).inv()
    def local(pos):
        return rot.apply(pos-box[:,:3])
    def stray(name):
        p=local(objects[name][:,:3])
        return bool(((abs(p[:,0])<.145)&(abs(p[:,1])<.10)&(p[:,2]>.001)&(p[:,2]<.09))[-25:].any())
    info,near = {},[]
    for name in targets:
        o=objects[name]
        speed = np.linalg.norm(o[:,7:10],axis=-1)
        near.append((abs(o[:,:3]-box[:,:3])<[.14,.14,.12]).all(1)&(speed<.5))
        # Apple center follows measure57. Other geometry is a root-position proxy only.
        pos = xyz(o,.036) if name=="apple" else o[:,:3]
        gap = np.linalg.norm(pos[:,None,:]-hands,axis=-1)
        lifted = (pos[:,2]-pos[19,2])>.025
        holds = [a for a in range(2) if sustained((lifted & (gap[:,a]<.055) & closed[:,a])[20:],15)]
        p=local(pos)
        inside=(abs(p[:,0])<.118)&(abs(p[:,1])<.078)&(p[:,2]>.026)&(p[:,2]<.080)
        released=bool((gap[-25:]>.08).all() and any((arm[-25:,7*a+6]>4).all() for a in holds))
        stable=bool((inside[-25:]&(speed[-25:]<.05)).all())
        info[name]=dict(arms=holds,held=bool(holds),stable=stable,released=released,
                        pass_proxy=bool(holds and stable and released))
    np.testing.assert_array_equal(np.all(near,axis=0),hit)
    wrong = {name:stray(name) for name in objects if name not in (*targets,basket)}
    return dict(targets=info,distractors=wrong,native_agrees=True,strict=None,
                proxy=bool(all(r["pass_proxy"] for r in info.values()) and
                           not any(wrong.values()) and withdraw[-10:].all()))


def blocks(arm,obj,hit,names,home):
    from score65 import score
    # Old fixed arm convention solely for retrospective scoring. The model is unconstrained.
    out=score(arm,obj,hit,names,home,[True]*3)
    return dict(proxy=out["event"],strict=out["event"],native_agrees=True,
                stable=out["count"],transfers={k:p["event"] for k,p in out["pieces"].items()})


def termination(hit,drop,outcome):
    """Score first termination separately from evidence in the extended horizon.

    Simultaneous success and drop are retained as both raw flags. The conservative
    native score counts only successes strictly before the first drop. Any drop
    invalidates the full-horizon proxy, including one following a transient success.
    """
    def first(mask):
        indices=np.flatnonzero(mask)
        return int(indices[0]+1) if indices.size else None
    a,b=first(hit),first(drop)
    adjusted=dict(outcome,native_at=a,drop_at=b,native_any=a is not None,dropped=b is not None,
                  native=a is not None and (b is None or a<b),proxy_raw=bool(outcome["proxy"]))
    adjusted["proxy"]=adjusted["proxy_raw"] and b is None
    if adjusted["strict"] is not None and b is not None:
        adjusted["strict"]=False
    return adjusted


def panel(j):
    from score51 import _tcp
    from interface57 import withdrawal
    d = Path("runs")/j["run"]
    require((Path("logs")/(j["run"]+".exit")).read_text().strip()=="0","no success exit")
    cfg = T.read(d/"config.json")
    require(cfg["job"]==dict(j,policy={"group":j["policy"]}) and
            cfg["task"]==j["task"] and abs(cfg["dt"]-1/30)<1e-7,"config")
    with np.load(d/"state.npz",allow_pickle=False) as z, np.load(d/"network.npz",allow_pickle=False) as w:
        data = {k:z[k] for k in z.files}
        trace = {k:w[k] for k in w.files}
    require(not data["done"].any() and all(np.isfinite(v).all() for v in (*data.values(),*trace.values())),
            "reset or nonfinite values")
    require(data["success"].shape in ((H,N),(H,N,1)) and data["done"].shape==(H,N,2),
            "missing success term")
    tracked=live.DropTrace.key in cfg["terms"]
    require(trace["dropped"].shape==((H if tracked else 0),N) and
            trace["dropped"].dtype==np.bool_ and (j["task_id"]!=1 or tracked),"missing drop term")
    native,edits,tracking,delta = actions(j,data,trace)
    rows=[]
    files=["state.npz","network.npz","config.json","result.json","trace.jsonl"]
    if j["task_id"]==1:
        files.append("fruit.json")
    for i,seed in enumerate(j["seeds"]):
        m_arm = data["arm"][:,i]
        home = cfg["home"][i]
        retreat = withdrawal(m_arm,home,tolerance=.05)
        hit = data["success"][:,i].reshape(H).astype(bool)
        names = cfg["objects"]
        objs = {k:data["objects"][:,i,c] for c,k in enumerate(names)}
        if j["task_id"]==0:
            outcome = blocks(m_arm,data["objects"][:,i],hit,names,home)
        elif j["task_id"]==1:
            outcome = fruits(m_arm,objs,hit,retreat,T.read(d/"fruit.json"))
        else:
            outcome = buttons(data["force"][:,i],hit,retreat)
        outcome=termination(hit,trace["dropped"][:,i],outcome)
        gap = np.linalg.norm(_tcp(m_arm[:,:7])-_tcp(m_arm[:,7:]),axis=-1)*1000
        rows.append(dict(seed=seed,group=j["policy"],task=j["task"],training=j["training"],
                         home=bool(retreat[-10:].all()),near=bool((gap<105).any()),
                         min_mm=float(gap.min()),edits=int(edits[i].sum()),total=7980,
                         task_edits=0,edit_fifth=int(edits[i,-1].sum()),tracking_mm=float(tracking[i]),
                         native_error=native[i].tolist(),
                         settled={k:v[19,:3].tolist() for k,v in objs.items()},**outcome))
    latency = trace["latency_ms"]
    require(latency.shape==(114,),"latency count")
    return dict(job=j["run"],source={k:T.sha(d/k) for k in files},rows=rows,
                max_actor_error=delta,latency_ms=np.percentile(latency,[50,95,99]).tolist(),
                over_budget=int((latency>1000/6).sum()))


def verify(jobs):
    import torch
    torch.set_num_threads(2)
    stage = jobs[0]["stage"]
    require(jobs==live.jobs(stage,Path(live.OUT)),"job list drift")
    records=[panel(j) for j in jobs]
    summary={}
    for task in live.TASKS:
        table=summary[task]={}
        for b in records:
            rows=b["rows"]
            if rows[0]["task"]!=task:
                continue
            g=rows[0]["group"]
            require(len(rows)==N and [r["seed"] for r in rows]==live.roots(stage,live.TASKS.index(task)),
                    "per-task roots")
            table[g]=dict(n=N,**{k:sum(int(r[k]) for r in rows) for k in
                          ("native","native_any","dropped","proxy","proxy_raw","home","near","native_agrees")},
                          edits=sum(r["edits"] for r in rows),fifth=sum(r["edit_fifth"] for r in rows),
                          tracking_mm=float(np.mean([r["tracking_mm"] for r in rows])))
        require(len(table)==(1 if stage=="dev" else 4),"model count")
    return dict(records=records,episodes=len(jobs)*N,summary=summary)
