"""Regression on the *previous* twelve alerts. Isolate one target; no training."""
import json,time,cv2,torch
import numpy as np
from bench57 import sense
from bench58 import execute
from replay58 import observe,read
from branch60 import restore_cases
from actions60 import side
from pick51 import project
from sort04 import detect,interpolate
from study51 import digest,save
from study61 import ACTIONS
from retry61 import Retry61


def run(env,policy,d,j,task):
    cv2.setNumThreads(1)
    cls=Retry61
    if j.get('refine'):
        from refine61 import Refine61,shade
        cls=Refine61
        if j.get('tight'):
            from tight61 import Tight61
            cls=Tight61
        if j.get("landing"):
            from landing61 import Landing61
            cls=Landing61
    src=d.parent/j["parent"]
    assert all(digest(src/k)==v for k,v in j["hashes"].items())
    cfg=read(src/"config.json")
    core=env.unwrapped
    n=core.num_envs
    assert list(core.scene.rigid_objects.keys())==cfg["objects"]
    env.reset()
    for i,seed in enumerate(j["seeds"]):
        core.reset(seed=seed,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    rows=j["cases"]
    assert len(rows)==n and j["seeds"]==cfg["job"]["seeds"]
    fork=restore_cases(core,d,src,rows)
    home=np.asarray(cfg['home'])
    start=np.asarray([r["last"] if r else h for r,h in zip(rows,home)])
    with np.load(src/'state.npz') as z:
        states=[z['arm'][r['q']*5-1,i] if r else h for i,(r,h) in enumerate(zip(rows,home))]
    context=[dict(isolated=True,history=[]) for _ in rows]
    for line in (src/'trace.jsonl').read_text().splitlines():
        v=json.loads(line);i=v['i'];r=rows[i]
        if not r or v['q']>r['q']:continue
        for a in v['meta']['active']:
            if a['c']==r['c'] and 'pick' in a:context[i]['pick']=a['pick'][:2]
    clear=[]
    for r,h,st in zip(rows,home,start):
        sl=side(int(r['c']!=1)) if r else side(1)
        up=st[sl].copy();up[2]+=.06
        clear.append(np.vstack([interpolate(st[sl],up,10),interpolate(up,h[sl],30)]))
    tm=core.termination_manager
    term=tm.get_term_cfg("success")
    original=term.func
    def watch(en,**kw):return torch.zeros_like(original(en,**kw))
    term.func=watch
    tm.set_term_cfg("success",term)
    errors={}
    order=j["actions"]
    shift=j["seeds"][0]%len(order)
    order=order[shift:]+order[:shift]
    save(d/"config.json",dict(job=j,objects=cfg["objects"],order=order,home=cfg["home"],context=context))
    tick=time.monotonic()
    try:
        for action in order:
            key=ACTIONS[action]
            errors[key]=fork.restore(key)
            core.episode_length_buf.zero_()
            core.sim.render()
            last=start.copy()
            histories=[[] for r in rows]
            moves=[cls(action,r['c'],r['q'],st,h,np.asarray(r['goal']),np.asarray(r['base']),
                           r['label'],ctx.copy()) if r else None for r,st,h,ctx in zip(rows,last,home,context)]
            records=[]
            with (d/(key+".jsonl")).open("x") as log:
                for k in range(34):
                    requests=np.tile(last[:,None,:],(1,5,1))
                    for i,(r,m) in enumerate(zip(rows,moves)):
                        if not r:continue
                        if k:
                            _,ims,*_=sense(obs,policy,i)
                            det=detect(ims[0])
                            if j.get("refine") and k<=4:
                                det=shade(ims[0],det,r["c"])
                                if k==4:cv2.imwrite(str(d/f"{i}_{key}.jpg"),ims[0][:,:,::-1])
                            histories[i].append(det)
                        other=side(int(r["c"]!=1))
                        requests[i,:,other]=clear[i][k*5:k*5+5] if k<8 else home[i,other]
                        state=records[-1]['arm'][i] if k else states[i]
                        cmd,note,meta=m.step(r["q"]+k,histories[i],last[i],requests[i].copy(),state)
                        requests[i]=cmd
                        print(json.dumps(dict(i=i,k=k,note=note,meta=meta),allow_nan=False),file=log)
                    cmds=np.stack([project(a,b)[0] for a,b in zip(last,requests)])
                    for h,a in enumerate(execute(core,policy,cmds)):
                        obs,_,term_done,timeout,_=env.step(a)
                        ev=observe(core,obs,cfg["objects"])
                        ev.update(commands=cmds[:,h].copy(), request=requests[:,h].copy(),
                                  done=(term_done|timeout).cpu().numpy().copy())
                        records.append(ev)
                    last=cmds[:,-1].copy()
                    if k%10==0:print("PILOT",key,k,round(time.monotonic()-tick,2),flush=True)
            data={k:np.stack([r[k] for r in records]) for k in records[0]}
            assert len(records)==170 and not data["done"].any()
            np.savez_compressed(d/(key+"_roll.npz"),**data)
    finally:
        term.func=original
        tm.set_term_cfg("success",term)
    save(d/"restored.json",errors)
    print("PILOT DONE",order,round(time.monotonic()-tick,2),flush=True)
