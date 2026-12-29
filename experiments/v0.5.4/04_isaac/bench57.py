"""Shared clock and independent measurement. The controller receives only observations and task parameters."""
import time,json,os,base64,importlib,cv2
import numpy as np
import torch
from pathlib import Path
from bench44 import snapshot,observation
from study51 import save,digest
from sort04 import interpolate
from pick51 import project
import interface57 as I

def sense(obs,policy,i):
    req=policy.build_model_input(observation(obs,i))
    vs=[req['views'][k] for k in ('camera_front','camera_left','camera_right')]
    jpg=[base64.b64decode(v) for v in vs]
    ims=[cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for b in jpg]
    p=np.concatenate([req['state'][k] for k in ('follow1_pos','follow2_pos')]).astype(float)
    return p,ims,vs,jpg
def armstate(obs,n):
    return torch.cat([obs['policy'][k].reshape(n,-1)[:,:7] for k in ('follow1_pos','follow2_pos')],1).cpu().numpy().copy()
def run(env,policy,d,j,task):
    cv2.setNumThreads(1)
    core=env.unwrapped
    n=core.num_envs
    root=d.parent.parent
    mode=j['mode'];packets=j['packets']
    env.reset()
    for i,s in enumerate(j['seeds']):
        obs,_=core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    tm=core.termination_manager
    bot=core.scene.articulations['robot']
    start=armstate(obs,n)
    home=start.copy();home[:,[6,13]]=4.5
    objnames=list(core.scene.rigid_objects.keys())
    start_obj=snapshot(core)
    names=list(tm.active_terms)
    print('SCENE',task,objnames,names,core.step_dt,bot.joint_names,flush=True)
    print('START',start[0],flush=True)
    cfg=dict(job=j,task=task,start=start.tolist(),home=home.tolist(),joint_names=list(bot.joint_names),
             dt=float(core.step_dt),max_steps=int(core.max_episode_length),terms=names,objects=objnames,
             sensors=list(core.scene.sensors.keys()),initial={k:v.tolist() for k,v in start_obj.items()},
             code={p.name:digest(p) for p in (root/'src').glob('*57.py')})
    if task=='buttons_contact':
        # Manual per-slot resets do not guarantee that history is cleared on the next compute.
        # Capture and then clear the evaluation buffer once, before the first step, for all slots.
        history=getattr(core,'_buttons_contact_history_state',None)
        cfg['contact_history_before_clear']=history.tolist() if history is not None else None
        if history is not None:history.zero_()
    save(d/'config.json',cfg)
    actions=torch.empty((5,n,16),device=core.device)
    states=[];objects=[];joints=[];times=[];commands=[];done=[];hits=[];forces=[]
    warm=np.stack([np.hstack([interpolate(x,y,20) for x,y in zip(s.reshape(2,7),h.reshape(2,7))]) for s,h in zip(start,home)])
    last=start.copy()
    module=None
    memory=[I.History(task) for _ in range(n)]
    for i,h in enumerate(memory):h.reset(i)
    masks=[]
    if mode!='idle':
        assert mode in ('block','button','fruit','replay','sort')
        module=importlib.import_module(('bridge' if mode=='replay' else mode)+'57').Controller(d,dict(j.get('policy',{})),home.copy(),float(core.step_dt),str(core.device).split(':')[-1])
    key=next((t for t in names if t in ('success','all_blocks_placed') or 'success' in t),None)
    original=None
    if key:
        cfg0=tm.get_term_cfg(key)
        original=cfg0.func
        def watch(en,**kw):
            y=original(en,**kw)
            hits.append(y.cpu().numpy().copy())
            return torch.zeros_like(y) if j.get('extend',False) else y
        cfg0.func=watch
        tm.set_term_cfg(key,cfg0)
    tic=time.monotonic()
    try:
      with (d/'trace.jsonl').open('x') as log:
        for q in range(packets+1):
            t=time.monotonic()
            readings=[sense(obs,policy,i) for i in range(n)]
            if q in (0,4,packets) or q%j.get('every',5)==0:
                for i,(_,_,_,jpg) in enumerate(readings):
                    for k in (0,1,2):
                        if k==0 or q in (4,packets) or q%10==0:(d/f'{i}_{q:03}_{k}.jpg').write_bytes(jpg[k])
            frames=[]
            for i,(p,imgs,_,_) in enumerate(readings):
                tick=q*5*float(core.step_dt)
                context=memory[i].push(tick,p,dict(zip(I.VIEWS,imgs)),remaining_steps=max(0,int(core.max_episode_length)-q*5),
                  executed=None if not q else np.array(commands[-5:])[:,i],executed_at=None if not q else np.arange(q*5-4,q*5+1)*float(core.step_dt))
                frames.append(context)
            masks.append([c['valid'] for c in frames])
            latency=time.monotonic()
            current=np.stack([x[0] for x in readings])
            if module:
                module.context=frames
                pred,logs=module.act(q,[(x,y,z) for x,y,z,_ in readings],last.copy())
            else:pred,logs=np.tile(home[:,None,:],(1,5,1)),[{} for i in range(n)]
            if q==packets:break
            if q<4:pred=warm[:,q*5:q*5+5].copy()
            assert pred.shape==(n,5,14) and np.isfinite(pred).all()
            cmdlist=[]
            for i,p in enumerate(pred):
                if q>=4:cmd,events=project(last[i],p)
                else:cmd,events=p,[]
                I.check_packet(cmd)
                last[i]=cmd[-1];cmdlist.append(cmd)
                actions[:,i]=policy._response_to_action_chunk({'follow1_pos':cmd[:,:7],'follow2_pos':cmd[:,7:]},core,core.device)
                print(json.dumps(dict(i=i,q=q,obs=current[i].tolist(),meta=logs[i],safe=events),allow_nan=False,separators=(',',':')),file=log)
            log.flush()
            times.append([latency-t,time.monotonic()-latency])
            commands.extend(np.stack(cmdlist).transpose(1,0,2))
            if q%10==0:print('PACKET',q,round(time.monotonic()-tic,2),flush=True)
            for a in actions:
                obs,_,term,timeout,_=env.step(a)
                done.append(torch.stack([term,timeout],1).cpu().numpy().copy())
                states.append(armstate(obs,n))
                joints.append(bot.data.joint_pos.cpu().numpy().copy())
                snap=snapshot(core)
                if objnames:objects.append(np.stack([snap[k] for k in objnames],1))
                if task=='buttons_contact':
                    values=[]
                    for b in range(3):
                        z=core.scene.sensors[f'button_{b}_contact_sensor'].data.force_matrix_w
                        values.append(torch.linalg.norm(z,dim=-1).reshape(n,-1).amax(1))
                    forces.append(torch.stack(values,1).cpu().numpy().copy())
    finally:
        if original:
            cfg0.func=original
            tm.set_term_cfg(key,cfg0)
        if module and hasattr(module,'close'):module.close()
    np.savez_compressed(d/'state.npz',valid=masks,arm=states,objects=objects,joints=joints,commands=commands,done=done,success=hits,force=forces,times=times)
    result=dict(time=time.monotonic()-tic,count=len(states),success_key=key,terminations=np.array(done).sum(0).tolist(),
           success=np.array(hits).sum(0).tolist() if hits else [],ms=(np.mean(times,0)*1000).tolist())
    save(d/'result.json',result)
    print('END',result,flush=True)
