"""Post-study diagnostic only. Replay logged requests with a local yielding right arm."""
import json
import time
import numpy as np
import torch

from bench58 import execute
from focus59 import initialize
from fork56 import Fork
from replay58 import observe
from pick51 import project
from timing58 import tcp
from study51 import digest,save


def modify(mode,q,last,requests):
    # The reference is a recorded trajectory, not a freshly inferred control.
    # The detour needs only the current packet, last command and local clock.
    out=requests.copy()
    if q<60 or q>=66 or mode in ("original","repeat"):return out
    path=out[:,7:]
    if q==60:
        path[:]=last[7:]
        return out
    if mode=="delay":return out
    tip=tcp(path)
    if q in (61,62):
        path[:,2]+=np.maximum((.045 if mode=="over" else .012)-tip[:,2],0)
        if mode=="outside":
            path[:,0]+=np.minimum(-.075-tip[:,0],0)
    elif q==63:
        path[:,2]+=np.maximum(-.030-tip[:,2],0)
        if mode=="outside":
            path[:,0]+=np.minimum(-.045-tip[:,0],0)
    elif q==64:
        path[:,2]+=np.maximum(-.095-tip[:,2],0)
    return out


def run(env,policy,d,j,task):
    core=env.unwrapped
    src=d.parent/j["source"]
    assert task=="sort_blocks" and digest(src/"state.npz")==j["sha"]
    cfg=json.loads((src/"config.json").read_text())
    assert cfg["job"]["seeds"]==j["seeds"]
    with np.load(src/"state.npz") as z:
        history={k:z[k] for k in ("joints","objects","joint_target","commands","request")}
    env.reset()
    for i,s in enumerate(j["seeds"]):
        core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    initialize(core,cfg,history,j["first"])
    fork=Fork(core,d)
    tm=core.termination_manager
    term=tm.get_term_cfg("success")
    original=term.func
    def watch(e,**kw):return torch.zeros_like(original(e,**kw))
    term.func=watch
    tm.set_term_cfg("success",term)
    save(d/"config.json",dict(job=j,objects=cfg["objects"],code=digest(__file__)))
    tick=time.monotonic()
    try:
        for mode in j["order"]:
            fork.restore(mode)
            last=history["commands"][j["first"]-1].copy()
            records=[]
            for q in range(j["first"]//5,j["last"]//5):
                req=history["request"][q*5:q*5+5].transpose(1,0,2).copy()
                # Keep all non-focus slots unchanged; this is not a deployable selector.
                req[0]=modify(mode,q,last[0],req[0])
                cmd=np.stack([project(a,b)[0] for a,b in zip(last,req)])
                last=cmd[:,-1].copy()
                for step,a in enumerate(execute(core,policy,cmd)):
                    obs,_,done,timeout,_=env.step(a)
                    assert not (done|timeout).any()
                    data=observe(core,obs,cfg["objects"])
                    data.update(commands=cmd[:,step].copy(),request=req[:,step].copy())
                    records.append(data)
                if q%10==0:print("CROSS",mode,q,round(time.monotonic()-tick,2),flush=True)
            np.savez_compressed(d/(mode+"_roll.npz"),**{k:np.stack([e[k] for e in records]) for k in records[0]})
    finally:
        term.func=original
        tm.set_term_cfg("success",term)
