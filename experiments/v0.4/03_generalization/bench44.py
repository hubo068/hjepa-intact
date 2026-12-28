"""Vectorized runs of official bimanual sort_blocks. Log first episode only per environment."""
import os,sys,json,base64,time,hashlib
from pathlib import Path
import cv2
import torch
import numpy as np
from control43 import CrossController

def snapshot(core):
    return {k:torch.cat([b.data.root_pos_w-core.scene.env_origins,b.data.root_quat_w,b.data.root_lin_vel_w],dim=1).cpu().numpy()
            for k,b in core.scene.rigid_objects.items()}

def observation(obs,i):
    return {group:{k:x[i:i+1] for k,x in obs[group].items()} for group in ('policy','camera_obs')}

def run(env,policy,out):
    cv2.setNumThreads(1)
    core=env.unwrapped
    n=core.num_envs
    seeds=list(map(int,os.environ['SEEDS44'].split(',')))
    cases=os.environ.get('CASES44','clean').split(',')
    variants=os.environ.get('VAR44','original').split(',')
    if len(cases)==1:cases=cases*n
    if len(variants)==1:variants=variants*n
    assert len(seeds)==len(cases)==len(variants)==n
    print('BATCH44',seeds,cases,variants)
    fast=os.environ.get('FAST44')=='1'
    cfg=dict(seeds=seeds,cases=cases,variants=variants,fast=fast,files={})
    v50=os.environ.get('CROSS43')=='bench50'
    v45=os.environ.get('CROSS43')=='bench45'
    if v50:
        from interface50 import Manager,make_controller,metadata
        cfg.update(metadata(out.parent.parent))
    if v45:
        cfg.update(version='V0.4/45',dense=os.environ.get('DENSE45')=='1')
        for name in ['control45','contact45','learn45','worker45','protocol45','advice45']:
            p=Path(__file__).with_name(name+'.py')
            if p.exists():cfg['files'][name]=hashlib.sha256(p.read_bytes()).hexdigest()
        if set(variants).intersection(('intact','guarded')):
            cfg['head']=hashlib.sha256((out.parent/'v045_train'/'head.npz').read_bytes()).hexdigest()
        if 'sensors' in variants:
            cfg['sensors']=hashlib.sha256((out.parent/'v045_train'/'sensors.npz').read_bytes()).hexdigest()
    for name in ['bench44','control43','control44','worker44','grasp04','sort04','moves43','scene_isaac04','advice44','stress44','run43','actor43','serve04','speed44']:
        p=Path(__file__).with_name(name+'.py')
        if p.exists():cfg['files'][name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    env.reset()
    for i,seed in enumerate(seeds):
        obs,_=core.reset(seed=seed,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    initial=snapshot(core)
    (out/'initial.json').write_text(json.dumps({k:v.tolist() for k,v in initial.items()}))
    print('INIT44',np.round(initial['yellow_brick'][:,:3],4).tolist())
    # Local coordinates in every cloned robot must coincide with the client's origin.
    root=core.scene['robot'].data
    relative=root.root_pos_w-core.scene.env_origins
    assert (relative-relative[0]).abs().max()<.0001
    assert (root.root_quat_w-root.root_quat_w[0]).abs().max()<.0001
    advisor=None
    if v50:
        if any(v not in ('geometry','endpoint','noactor','rules') for v in variants):
            advisor=Manager(str(core.device).split(':')[-1],out)
    elif v45:
        if set(variants).intersection(('intact','guarded')):
            from advice45 import Advisor
            advisor=Advisor(str(core.device).split(':')[-1],out)
    elif any(v not in ('original','rules','delay') for v in variants):
        from advice44 import Advisor
        advisor=Advisor(str(core.device).split(':')[-1],out)
    agents=[]
    for i,v in enumerate(variants):
        if v50:
            ctrl=make_controller(v,advisor,out.parent.parent,cases[i])
        elif v45:
            from control45 import Recovery
            if v=='sensors':
                from advice45 import Sensors
                ctrl=Recovery(v,Sensors(out.parent/'v045_train'/'sensors.npz'))
            else:ctrl=Recovery(v,advisor)
            ctrl.legacy=cases[i]=='legacy'
        elif v=='original':ctrl=CrossController('tilt')
        elif v=='delay':
            from speed44 import FixedDelay
            ctrl=FixedDelay(legacy=cases[i]=='monitor')
        else:
            if fast:from speed44 import Faster as Adaptive
            else:from control44 import Adaptive
            ctrl=Adaptive(v,advisor,legacy=cases[i]=='monitor')
        agents.append(ctrl)
    perturb=[None]*n
    for i,case in enumerate(cases):
        if case not in ('clean','monitor','legacy','short_place'):
            from stress44 import Stress
            perturb[i]=Stress(case)
    f=(out/'trace.jsonl').open('w')
    results=[None]*n
    starts=time.monotonic()
    actions=torch.zeros((5,n,16),dtype=torch.float32,device=core.device)
    sampled=[]
    for q in range(120):
        objects=snapshot(core)
        for i,ctrl in enumerate(agents):
            if results[i] is not None:continue
            req=policy.build_model_input(observation(obs,i))
            views=[req['views'][k] for k in ['camera_front','camera_left','camera_right']]
            raw=[base64.b64decode(v) for v in views]
            images=[cv2.imdecode(np.frombuffer(v,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for v in raw]
            state=np.concatenate([req['state'][k] for k in ['follow1_pos','follow2_pos']])
            p=perturb[i]
            if p is not None:images=p.camera(images,q)
            if v45 or v50:ctrl.frame_bytes=views if p is None or 'mask' not in p.log else None
            stage,ref=ctrl.step(images,state)
            sent=ref if p is None else p.act(ctrl,stage,ref,q)
            # Track the commanded setpoint even when the actuator test substitutes a path.
            ctrl.last=sent[-1].reshape(2,7).copy()
            assert sent.shape==(5,14) and np.isfinite(sent).all()
            actions[:,i]=policy._response_to_action_chunk({'follow1_pos':sent[:,:7],'follow2_pos':sent[:,7:]},core,core.device)
            row=dict(i=i,q=q,arm=ctrl.arm,color=ctrl.color,leg=ctrl.leg,attempt=ctrl.attempt,stage=stage,
                     events=ctrl.events,obs=state.tolist(),sent=sent.tolist(),det=ctrl.det[-1].tolist(),wrist=ctrl.wrist[-1].tolist(),
                     objects={k:v[i].tolist() for k,v in objects.items()},stress=p.log if p else [])
            if v50:
                row.update(phase50=ctrl.memory.phase.tolist(),verified=sorted(ctrl.book.completed) if ctrl.verify else [],
                           unresolved=sorted(ctrl.book.pending),skill=ctrl.book.active)
                if getattr(ctrl,'perturbed',False):row['stress']=['short_place']
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if v50 or q in (0,4,119) or ctrl.events or p is not None or cases[i] in ('monitor','legacy') or fast or (v45 and (cfg['dense'] or stage in ('check','carry','lower'))):
                if p and 'mask' in p.log:raw[0]=cv2.imencode('.jpg',images[0][:,:,::-1])[1].tobytes()
                for cam,jpg in enumerate(raw):
                    (out/f'{i}_{q:03}_{cam}.jpg').write_bytes(jpg)
            if ctrl.events:print('EV44',i,q,[(e['kind'],e['leg'],e.get('verdict','')) for e in ctrl.events])
        if q%10==0:print('AT44',q,round(time.monotonic()-starts,2),[a.leg for a in agents],flush=True)
        for j,a in enumerate(actions):
            obs,_,done,timed,_=env.step(a)
            end=(done|timed).cpu().tolist()
            sampled.append(torch.stack([core.scene[c+'_brick'].data.root_pos_w-core.scene.env_origins for c in ('red','yellow','green')],1).cpu().numpy())
            if any(end):
                for i,finished in enumerate(end):
                    if finished and results[i] is None:
                        score=bool(core.termination_manager.get_term('success')[i])
                        results[i]=dict(i=i,seed=seeds[i],case=cases[i],variant=variants[i],steps=q*5+j+1,success=score,
                                        terminated=bool(done[i]),truncated=bool(timed[i]))
                        print('END44',results[i],flush=True)
                (out/'results.json').write_text(json.dumps(results,indent=2))
            if all(results):break
        if all(results):break
    f.close()
    if advisor:advisor.close()
    assert all(results),results
    np.save(out/'brick_xyz.npy',np.stack(sampled))
    print('COMPLETE44',sum(x['success'] for x in results),n,round(time.monotonic()-starts,2))
