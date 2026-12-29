"""Restore saved sensor and physical states. Each selected slot runs to step 590.

No online control has access to object poses, simulator success or contacts.
A batch can contain several local clocks. Padding after a slot's deadline is
ignored and never observed by its controller.
"""
import time,json,cv2,torch
import numpy as np
from fork56 import Fork,flat,exported,extras,dump
from bench57 import sense
from bench58 import execute
from replay58 import observe,read
from live61 import Live61
from unittest.mock import patch
from adaptive61 import Adaptive61
import live61
from guard60 import Guard60
from collect60 import Worker60
from study51 import save,digest
from pick51 import project
from interface57 import check_packet


def load(core,d,cases):
    fork=object.__new__(Fork)
    fork.core,fork.out=core,d
    fork.st,fork.aux=exported(core),extras(core)
    fork.ref=flat(fork.st,fork.aux)
    for i,r in enumerate(cases):
        if r is None:continue
        assert r['slot']==i
        src=d.parent/r["parent"]
        sig=read(src/f"event_{i}.json")
        assert sig=={k:v for k,v in r.items() if k!='parent'}
        p=src/f'physical_{i}.npz'
        assert digest(p)==r['phy_sha']
        with np.load(p) as saved:
            assert set(fork.ref)==set(saved.files)
            for k,t in fork.ref.items():t[i].copy_(torch.as_tensor(saved[k],device=t.device))
        assert int(fork.ref['episode'][i])==r['q']*5
    dump(d/'fork.npz',fork.ref)
    return fork


def run(env,policy,d,j,task):
    cv2.setNumThreads(1)
    core=env.unwrapped
    n=core.num_envs
    env.reset()
    cases=j["cases"]
    for i,seed in enumerate(j["seeds"]):
        core.reset(seed=seed,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    assert n==len(cases)==10 and core.max_episode_length==600
    names=list(core.scene.rigid_objects.keys())
    fork=load(core,d,cases)
    active=[i for i,x in enumerate(cases) if x]
    length=max(118-cases[i]['q'] for i in active)
    orig=core.termination_manager.get_term_cfg("success")
    success=orig.func
    def watch(en,**kw):return torch.zeros_like(success(en,**kw))
    worker=Worker60(str(core.device).split(':')[-1],d)
    save(d/'config.json',dict(job=j,objects=names,weight=worker.sha,length=length))
    orig.func=watch
    core.termination_manager.set_term_cfg("success",orig)
    tick=time.monotonic()
    try:
        for spec in j["variants"]:
            key=spec['name']
            errors=fork.restore(key)
            save(d/(key+'_restore.json'),errors)
            core.episode_length_buf.zero_()
            core.sim.render()
            modules={}
            last=np.zeros((n,14))
            for i in active:
                r=cases[i]
                modules[i]=Live61.resume(d.parent/r["parent"],r,worker)
                ctrl,q,last[i],state,out,row,ev=modules[i]
                if spec.get('old_guard'):ctrl.guards[0]=Guard60(ctrl.home[0])
            last[[i for i in range(n) if i not in active]]=modules[active[0]][0].home[0]
            records=[]
            with (d/(key+".jsonl")).open("x") as logfile:
                for k in range(length):
                    requests=np.tile(last[:,None,:],(1,5,1))
                    cmds=requests.copy()
                    for i in active:
                        ctrl,q0,_,state,out,row,ev=modules[i]
                        q=q0+k
                        if q>=118:continue
                        if k==0:
                            with patch.object(live61,"Retry61",Adaptive61):
                                cmd=ctrl.control(0,q,state,last[i],out,row,ev,spec['action'])
                        else:
                            frame=sense(obs,policy,i)[:3]
                            state=frame[0]
                            for m in ctrl.moves[0].values():
                                if isinstance(m,Adaptive61) and m.c==1 and m.choice>=4 and k<=4:
                                    m.observe(frame[1][0])
                            pred,rows=ctrl.act(q,[frame],last[i:i+1].copy())
                            cmd=pred[0];row=rows[0]
                        requests[i]=cmd
                        issued,events=project(last[i],cmd)
                        check_packet(issued)
                        cmds[i]=issued
                        print(json.dumps(dict(i=i,q=q,k=k,obs=state.tolist(),meta=row,safe=events),
                                   allow_nan=False,separators=(',',':')),file=logfile)
                    for h,a in enumerate(execute(core,policy,cmds)):
                        obs,_,term,timeout,_=env.step(a)
                        ev=observe(core,obs,names)
                        ev.update(commands=cmds[:,h].copy(),request=requests[:,h].copy(),
                                  done=(term|timeout).cpu().numpy().copy())
                        records.append(ev)
                    last=cmds[:,-1].copy()
                    if k%10==0:print("FULL",key,k,length,round(time.monotonic()-tick,2),flush=True)
            data={k:np.stack([r[k] for r in records]) for k in records[0]}
            assert len(records)==5*length and not data["done"].any()
            np.savez_compressed(d/(key+"_roll.npz"),**data)
            print("DONE",key,round(time.monotonic()-tick,2),flush=True)
    finally:
        orig.func=success
        core.termination_manager.set_term_cfg("success",orig)
        worker.close()
