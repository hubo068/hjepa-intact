"""Three physical interventions from one saved state, with no simulator labels in Move60."""
import json
import time
import cv2
import numpy as np
import torch
from bench57 import sense
from bench58 import execute
from replay58 import observe
from fork56 import Fork, exported, extras, flat, dump
from actions60 import Move60, side, NAMES
from pick51 import project
from sort04 import detect, interpolate
from study51 import digest, save


def restore_cases(core,d,source,rows):
    # Preserve original environment slot (including world origin) for every row.
    fork=object.__new__(Fork)
    fork.core,fork.out=core,d
    fork.st,fork.aux=exported(core),extras(core)
    fork.ref=flat(fork.st,fork.aux)
    for i,r in enumerate(rows):
        if not r:continue
        assert i==r["slot"]
        with np.load(source/f"fork_{r['q']}.npz") as src:
            assert set(fork.ref)==set(src.files)
            for k,t in fork.ref.items():
                t[i].copy_(torch.as_tensor(src[k][i],device=t.device))
        assert fork.ref["episode"][i].item()==5*r["q"]
    dump(d/"fork.npz",fork.ref)
    return fork


def run(env,policy,d,j,task):
    cv2.setNumThreads(1)
    source=d.parent/j["parent"]
    assert all(digest(source/k)==v for k,v in j["hashes"].items())
    cfg=json.loads((source/"config.json").read_text())
    core=env.unwrapped
    n=core.num_envs
    assert list(core.scene.rigid_objects.keys())==cfg["objects"]
    env.reset()
    for i,seed in enumerate(j["seeds"]):
        core.reset(seed=seed,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    rows=j["cases"]
    assert len(rows)==n and j["seeds"]==cfg["job"]["seeds"]
    fork=restore_cases(core,d,source,rows)
    start=np.asarray([r["last"] if r else h for r,h in zip(rows,cfg["home"])])
    # No second task during the local training intervention. Clear the other
    # arm identically for all candidates, subject to the common projection.
    clear=[]
    for r,h,st in zip(rows,cfg["home"],start):
        c=r["c"] if r else 0
        sl=side(int(c!=1))
        up=st[sl].copy()
        up[2]+=.06
        clear.append(np.vstack([interpolate(st[sl],up,10),interpolate(up,np.asarray(h)[sl],30)]))
    tm=core.termination_manager
    term=tm.get_term_cfg("success")
    original=term.func
    def watch(en,**kw):return torch.zeros_like(original(en,**kw))
    term.func=watch
    tm.set_term_cfg("success",term)
    errors={}
    offset=(int(j["rank"])+j["seeds"][0])%3
    order=[(k+offset)%3 for k in range(3)]
    save(d/"config.json",dict(job=j,objects=cfg["objects"],order=order,home=cfg["home"]))
    tick=time.monotonic()
    try:
        for action in order:
            key=NAMES[action]
            errors[key]=fork.restore(key)
            # Each slot has a different original q. Reset the timeout counter
            # equally after the exact-state check. Score at the original deadlines.
            core.episode_length_buf.zero_()
            core.sim.render()
            last=start.copy()
            histories=[[] for r in rows]
            moves=[]
            for r,st,h in zip(rows,last,cfg["home"]):
                if not r:
                    moves.append(None)
                    continue
                sl=side(r["c"])
                moves.append(Move60(action,r["c"],r["q"],st[sl],np.array(h)[sl],
                                    np.array(r["goal"]),np.array(r["base"]),r["label"]))
            records=[]
            with (d/(key+".jsonl")).open("x") as log:
                for k in range(34):
                    requests=np.tile(last[:,None,:],(1,5,1))
                    for i,(r,m) in enumerate(zip(rows,moves)):
                        if not r:continue
                        if action==2 and 1<=k<=4:
                            _,ims,*_=sense(obs,policy,i)
                            histories[i].append(detect(ims[0]))
                        sl=side(r["c"])
                        other=side(int(r["c"]!=1))
                        requested,note,meta=m.step(r["q"]+k,histories[i],last[i,sl])
                        requests[i,:,sl]=requested
                        requests[i,:,other]=clear[i][k*5:k*5+5] if k<8 else np.asarray(r["home"])[other]
                        print(json.dumps(dict(i=i,k=k,note=note,meta=meta),allow_nan=False),file=log)
                    cmds=np.stack([project(a,b)[0] for a,b in zip(last,requests)])
                    for h,a in enumerate(execute(core,policy,cmds)):
                        obs,_,term_done,timeout,_=env.step(a)
                        ev=observe(core,obs,cfg["objects"])
                        ev.update(commands=cmds[:,h].copy(), request=requests[:,h].copy(),
                                  done=(term_done|timeout).cpu().numpy().copy())
                        records.append(ev)
                    last=cmds[:,-1].copy()
                    if k%10==0:print("FORK",key,k,round(time.monotonic()-tick,2),flush=True)
            data={k:np.stack([r[k] for r in records]) for k in records[0]}
            assert len(records)==170 and not data["done"].any()
            np.savez_compressed(d/(key+"_roll.npz"),**data)
    finally:
        term.func=original
        tm.set_term_cfg("success",term)
    save(d/"restored.json",errors)
    print("FORKED",order,round(time.monotonic()-tick,2),flush=True)
