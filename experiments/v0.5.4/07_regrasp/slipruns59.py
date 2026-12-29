"""Two ten-slot interventions, full imaged sort_blocks. Restore at 300 or 345,
then replay to 350. Identical 350 forks per GPU, no object labels in control.
"""
import json, time, numpy as np, torch
from scipy.spatial.transform import Rotation
from study51 import save,digest
from fork56 import Fork,exported
from replay58 import observe,array
from score51 import _tcp
from pick51 import project

SOURCE='v054s2_g2_05_sort'
BRANCHES=(['issued','tight','steady','loose','deep','repeat'],
          ['issued','smooth','still','square','gentle','repeat'])
STOP=445

def change(k,cmd,starts):
    y=cmd[350:STOP].copy()
    flags=np.zeros(y.shape[:2],bool)
    if k in ('issued','repeat'):return y,flags
    for i,s in enumerate(starts):
        if s[2]!=56:continue
        a=y[:,i,7:]
        xyz=_tcp(a)
        t=np.arange(351,STOP+1)
        if k in ('steady','tight','loose','gentle'):
            # right motor angles, smaller closes the parallel jaws
            a[t>=364,6]={'steady':1.88,'tight':1.53,'loose':2.06,'gentle':1.84}[k]
        if k in ('smooth','gentle'):
            # Online-compatible: use a smooth 65-mm vertical ramp from the last
            # commanded close pose, then hold. Carry reference begins after 415.
            m=(t>=371)&(t<=415)
            p=xyz[19].copy()
            z=np.clip((t[m]-370)/28,0,1)
            xyz[m]=p
            xyz[m,2]+=.065*z*z*(3-2*z)
        if k in ('still','gentle','square'):
            # Stop twisting during the final jaw closure. Optional zero roll.
            x=a[4,3:6].copy()
            if k=='square':
                x[0]=0.
                x[2]=np.rint(x[2]/(np.pi/2))*np.pi/2
            a[t>=356,3:6]=x
        if k=='deep':
            # Move 3 mm farther down only while clamping, retain same lift.
            xyz[:,2]-=.003*np.minimum(np.clip((t-350)/5,0,1),np.clip((390-t)/20,0,1))
        if k in ('still','gentle','square','deep','smooth'):
            a[:,:3]=xyz-Rotation.from_euler('xyz',a[:,3:6]).apply([.154,0,0])
        last=cmd[349,i]
        for j in range(0,len(a),5):
            y[j:j+5,i],events=project(last,y[j:j+5,i])
            flags[j:j+5,i]=[bool(v) for v in events]
            last=y[j+4,i]
    return y,flags

def sequence(core,env,policy,cmd,cfg):
    rows=[]
    for packet in cmd.reshape(-1,5,10,14):
        controls=torch.stack([policy._response_to_action_chunk(
            {'follow1_pos':p[:,:7],'follow2_pos':p[:,7:]},core,core.device)
            for p in packet.transpose(1,0,2)],dim=1)
        for a in controls:
            obs,_,done,timeout,_=env.step(a)
            row=observe(core,obs,cfg['objects'])
            row['done']=array(done|timeout)
            if cfg['sensor']:
                row['forces']=array(core.scene.sensors[cfg['sensor']].data.net_forces_w)
            rows.append(row)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}

def run(env,policy,d,g):
    core=env.unwrapped
    src=d.parent/SOURCE
    cfg=json.loads((src/'config.json').read_text())
    starts=json.loads((src/'starts.json').read_text())
    seeds=cfg['job']['seeds']
    assert seeds[1]==46914659 and seeds[9]==46447648 and cfg['job']['source']=='Full'
    assert cfg['job']['split']=='fresh' and cfg['job']['fix']=='both'
    # At 335 the historical hand bumped the green cube. The second panel
    # restores the last settled state after that event to isolate the grasp.
    start=345 if g else 300
    with np.load(src/'state.npz') as z:
        cmd=z['commands'];pose=z['objects'][start-1];q=z['joints'][start-1]
        speed=(q-z['joints'][start-2])/core.step_dt
        assert not z['done'][:STOP].any()
    env.reset()
    for i,s in enumerate(seeds):
        core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    st=exported(core)
    for k,name in enumerate(cfg['objects']):
        obj=st['rigid_object'][name]
        obj['root_pose'].copy_(torch.as_tensor(pose[:,k,:7],device=core.device))
        obj['root_pose'][:,:3]+=core.scene.env_origins
        obj['root_velocity'].zero_()
        if g:obj['root_velocity'][:,:3].copy_(torch.as_tensor(pose[:,k,7:10],device=core.device))
    robot=st['articulation']['robot']
    robot['joint_position'].copy_(torch.as_tensor(q,device=core.device))
    robot['joint_velocity'].zero_()
    if g:robot['joint_velocity'].copy_(torch.as_tensor(speed,device=core.device))
    core.scene.reset_to(st)
    core.scene.articulations['robot'].set_joint_position_target_index(target=robot['joint_position'])
    core.scene.write_data_to_sim();core.sim.forward()
    core.episode_length_buf.fill_(start)
    names=list(core.scene.sensors)
    sensor='right_gripper_contact' if 'right_gripper_contact' in names else None
    print('SENSOR',names,flush=True)
    bodies=list(core.scene.sensors[sensor].body_names) if sensor else []
    spec=dict(source=SOURCE,objects=cfg['objects'],joint=cfg['joint'],starts=starts,seeds=seeds,
              gpu=g,branches=BRANCHES[g],stop=STOP,dt=core.step_dt,sensor=sensor,bodies=bodies,start=start,
              history_sha=digest(src/'state.npz'),code_sha=digest(d.parent.parent/'src/slipruns59.py'))
    save(d/'config.json',spec)
    print('BEFORE',time.ctime(),bodies)
    pre=sequence(core,env,policy,cmd[start:350],spec)
    assert not pre['done'].any()
    np.savez_compressed(d/'before.npz',**pre)
    fork=Fork(core,d)
    for k in BRANCHES[g]:
        fork.restore(k)
        y,flags=change(k,cmd,starts)
        res=sequence(core,env,policy,y,spec)
        np.savez_compressed(d/(k+'_roll.npz'),cmd=y,flags=flags,**res)
        print('ROLL',k,'resets',res['done'].sum(),time.ctime(),flush=True)
