"""Instrument the official sort_blocks builder for diagnostic, given-point grasps."""
import argparse
import os
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
args.enable_cameras=os.environ.get('CAMERA_CHECK')=='1'
app=AppLauncher(args).app
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from maniparena_sim.environment.registry import bootstrap_arena_registry
bootstrap_arena_registry()
from maniparena_sim.environment.builder import build_eval_gym_env
from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy, RobotPolicyConfig

out=Path(os.environ['PROJECT'])/'runs'/os.environ['RUN']
env=build_eval_gym_env('sort_blocks',dict(enable_cameras=args.enable_cameras,enable_recording=False,num_envs=int(os.environ.get('BATCH43',1)),
          policy_config=dict(instruction='sort the blocks')),headless=True,device=args.device).gym_env
core=env.unwrapped
bot=core.scene['robot']
policy=RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,action_chunk_length=5,interpolation_multiplier=1))

def array(t):
    return t[0].detach().cpu().numpy().copy()
def obsarm(obs):
    return np.stack([array(obs['policy'][k]) for k in ['follow1_pos','follow2_pos']])
def objects():
    return {k:np.r_[array(v.data.root_pos_w),array(v.data.root_quat_w),array(v.data.root_lin_vel_w)].tolist()
            for k,v in core.scene.rigid_objects.items()}

def trajectory(start,end,n):
    t=np.arange(1,n+1)/n
    t=.5-.5*np.cos(t*np.pi)
    path=start+(end-start)*t[:,None,None]
    for i in range(2):
        path[:,i,3:6]=Slerp([0,1],R.from_euler('xyz',[start[i,3:6],end[i,3:6]]))(t).as_euler('xyz')
    return path

@torch.inference_mode()
def trial(tag,color='yellow',arm=0,dz=.17,yawoff=0.,close=1.9,op=5.,seed=42,place=False):
    obs,_=env.reset(seed=seed)
    home=obsarm(obs)
    print('HOME',home.round(4).tolist(),array(bot.data.root_quat_w),list(core.scene.rigid_objects))
    print('JOINT',bot.joint_names,array(bot.data.joint_pos))
    cmd=home.astype(float)
    rows=[]
    def move(stage,end,n):
        nonlocal cmd,obs
        path=trajectory(cmd,end,n)
        for j in range(0,n,5):
            payload={'follow1_pos':path[j:j+5,0],'follow2_pos':path[j:j+5,1]}
            chunk=policy._response_to_action_chunk(payload,core,core.device)
            for a,s in zip(chunk,path[j:j+5]):
                obs,_,done,timed,_=env.step(a[None])
                if done.any() or timed.any(): raise RuntimeError('unexpected reset')
                hand=obsarm(obs)
                rows.append(dict(stage=stage,cmd=s.tolist(),ee=hand.tolist(),object=objects(),
                    joint=array(bot.data.joint_pos).tolist(),
                    contact=array(core.scene[['left','right'][arm]+'_gripper_contact'].data.net_forces_w).tolist()))
        cmd=end.copy()
        print('STEP',tag,len(rows),stage,'target',cmd[arm].round(3),'ee',hand[arm].round(3),
              'block',[(k,np.round(v[:3],4).tolist()) for k,v in objects().items() if color in k])
    c=cmd.copy()
    c[arm,6]=op
    move('settle',c,20)
    print('OBJECT',objects())
    key=next(k for k in objects() if color in k and ('brick' in k or 'block' in k))
    p=np.array(objects()[key])
    yaw=(R.from_quat(p[3:7]).as_euler('xyz')[2]+np.pi/4)%(np.pi/2)-np.pi/4+yawoff
    if place:
        yaw=yawoff
        for stage,z,g,n in [('approach',.075,op,45),('descend',0.,op,20),('align',0.,op,10),('close',0.,close,15),
                            ('grip',0.,close,10),('lift',.062,close,25)]:
            c[arm]=[p[0],p[1],p[2]+dz+z,0.,np.pi/2,yaw,g]
            move(stage,c,n)
        dest=np.array(objects()[{'red':'pink'}.get(color,color)+'_paper'])[:2]
        dest[0]-=.030
        if color=='green': dest[1]-=.055
        a=np.deg2rad(66)
        for stage,z,g,n in [('carry',-.157,close,35),('lower',-.18,close,10),('pause',-.18,close,5),('open',-.18,op,15),('wait',-.18,op,15)]:
            c[arm]=[dest[0]-.154*np.cos(a),dest[1],z+.154*np.sin(a),0.,a,0.,g]
            move(stage,c,n)
    else:
        for stage,z,g,n in [('approach',.11,op,55),('descend',0.,op,30),('align',0.,op,15),('close',0.,close,20),
                            ('lift',.095,close,30),('hold',.095,close,20),('release',.095,op,20),('withdraw',.14,op,25)]:
            c[arm]=[p[0],p[1],p[2]+dz+z,0.,np.pi/2,yaw,g]
            move(stage,c,n)
    (out/(tag+'.json')).write_text(json.dumps(dict(key=key,arm=arm,point=p.tolist(),rows=rows)))
    print('SAVED',tag)

@torch.inference_mode()
def reset_views():
    import base64
    # Record exact front JPEGs for a separate offline audit against settled poses.
    for seed in range(42,53):
        obs,_=env.reset(seed=seed)
        arm=obsarm(obs)
        target=arm.copy()
        target[:,6]=5.
        path=trajectory(arm,target,20)
        sample={}
        for j in range(0,20,5):
            payload={'follow1_pos':path[j:j+5,0],'follow2_pos':path[j:j+5,1]}
            for a in policy._response_to_action_chunk(payload,core,core.device):
                obs,_,done,timed,_=env.step(a[None])
                if done.any() or timed.any(): raise RuntimeError('unexpected reset')
            t=j+5
            jpeg=policy.build_model_input(obs)['views']['camera_front']
            (out/f'seed_{seed}_{t}.jpg').write_bytes(base64.b64decode(jpeg))
            sample[t]=objects()
        (out/f'seed_{seed}.json').write_text(json.dumps(sample))
        print('VIEW',seed,[np.round(v[:3],3).tolist() for k,v in sample[20].items() if 'brick' in k])

@torch.inference_mode()
def verify_release():
    """Separate dynamics replay, including withdrawal after the official cutoff."""
    import copy
    root=Path(os.environ['PROJECT'])/'runs'/os.environ['REPLAY_SORT']
    seq=json.loads((root/'continuation.json').read_text())
    print('REPLAY',root,len(seq))
    assert len(seq)==119
    manager=core.termination_manager
    term=manager.get_term_cfg('success')
    observe=copy.copy(term)
    flags=[]
    def record(e,**kwargs):
        ok=term.func(e,**kwargs)
        flags.append(bool(ok[0]))
        return torch.zeros_like(ok)
    observe.func=record
    manager.set_term_cfg('success',observe)
    obs,_=env.reset(seed=int(os.environ.get('REPLAY_SEED',42)))
    initial=obsarm(obs)
    flags.clear()
    rows=[]
    for step in seq:
        path=np.array(step['sent']).reshape(5,2,7)
        chunk=policy._response_to_action_chunk({'follow1_pos':path[:,0],'follow2_pos':path[:,1]},core,core.device)
        for a in chunk:
            obs,_,done,timed,_=env.step(a[None])
            if done.any() or timed.any(): raise RuntimeError('unexpected reset')
            assert len(flags)==len(rows)+1
            hand=obsarm(obs)
            rows.append(dict(stage=step['stage'],ee=hand.tolist(),object=objects(),matched=flags[-1],
                        home_mm=(1000*np.linalg.norm(hand[:,:3]-initial[:,:3],axis=1)).tolist(),
                        contact=[float(torch.linalg.vector_norm(core.scene[s+'_gripper_contact'].data.net_forces_w,dim=-1).max()) for s in ('left','right')]))
        if len(rows)%50==0 or len(rows)>=490:
            print('REPLAY_STEP',len(rows),step['stage'],rows[-1]['matched'],hand[:,6],rows[-1]['home_mm'])
    (out/'extended.json').write_text(json.dumps(dict(source=root.name,rows=rows)))
    print('REPLAY_END',sum(flags),flags.index(True)+1 if any(flags) else None,all(flags[-10:]))

@torch.inference_mode()
def visual_layout(seed):
    """Same geometry policy on a selected reset. Judge using unchanged termination manager."""
    import base64, cv2, sys
    sys.path.insert(0,str(Path(os.environ['PROJECT'])/'src'))
    from sort04 import Sort,detect
    ctrl=Sort()
    obs,_=env.reset(seed=seed)
    rows=[]
    closed=False
    with (out/f'layout_{seed}.jsonl').open('w') as f:
        for i in range(120):
            jpeg=base64.b64decode(policy.build_model_input(obs)['views']['camera_front'])
            (out/f'front_{seed}_{i:03}.jpg').write_bytes(jpeg)
            rgb=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            state=obsarm(obs).reshape(14)
            det=detect(rgb)
            stage,actions=ctrl.step(det,state)
            if i%10==0 or ctrl.events: print('VISUAL',seed,i,stage,ctrl.events)
            chunk=policy._response_to_action_chunk({'follow1_pos':actions[:,:7],'follow2_pos':actions[:,7:]},core,core.device)
            # All measurements below are for the offline audit, never fed to Sort.
            print(json.dumps(dict(index=i,observation=state.tolist(),stage=stage,sent=actions.tolist(),
                    detections=det.tolist(),plans=ctrl.events,objects=objects()),allow_nan=False),file=f,flush=True)
            for a in chunk:
                obs,_,done,timed,_=env.step(a[None])
                success=bool(core.termination_manager.get_term('success')[0])
                closed=bool(done[0] or timed[0])
                rows.append(dict(stage=stage,success=success,terminated=bool(done[0]),truncated=bool(timed[0])))
                if closed: break
            if closed: break
    result=dict(seed=seed,steps=len(rows),queries=i+1,**rows[-1])
    (out/f'result_{seed}.json').write_text(json.dumps(result))
    print('LAYOUT_END',result)

try:
    if os.environ.get('CROSS43'):
        import sys
        sys.path.insert(0,str(Path(os.environ['PROJECT'])/'src'))
        if os.environ['CROSS43']=='reach45':
            from reach45 import run
        elif os.environ['CROSS43']=='slip44':
            from slip44 import run
        elif os.environ['CROSS43'] in ('bench44','bench45','bench50'):
            from bench44 import run
        elif os.environ['CROSS43']=='sweep':
            from sweep43 import run
        else:
            from run43 import run
        with torch.inference_mode():
            run(env,policy,out)
    elif os.environ.get('LAYOUT_SEEDS'):
        assert args.enable_cameras
        for seed in map(int,os.environ['LAYOUT_SEEDS'].split(',')): visual_layout(seed)
    elif os.environ.get('REPLAY_SORT'):
        verify_release()
    elif args.enable_cameras:
        reset_views()
    else:
        trial('base')
        trial('redx','red',1,.175,np.pi/2,place=True)
        trial('yel','yellow',place=True)
        trial('greenx','green',1,.175,np.pi/2,place=True)
finally:
    env.close()
    app.close()
