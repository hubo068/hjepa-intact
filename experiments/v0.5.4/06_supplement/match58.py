"""Recreate t=300 before the right arm first moves on green, then drive 70 original commands.
Velocities/solver state in the old recording are incomplete, so this is a separate panel.
"""
import torch,numpy as np,json,time
from bench57 import armstate,snapshot
from fork56 import Fork,exported
from replay58 import sequence,change
from study51 import save,digest
from score51 import _tcp
from timing58 import attitude
from pick51 import project

def run(env,policy,d,j,task):
    core=env.unwrapped;src=d.parent/j['reference']
    cfg=json.loads((src/'config.json').read_text());names=cfg['objects']
    assert digest(src/'state.npz')==j['sha256'] and cfg['job']['seeds']==j['seeds']
    with np.load(src/'state.npz') as x:
        cmd=x['commands'];pose=x['objects'][299];q=x['joints'][299]
        assert not x['done'][:415].any()
    env.reset()
    for i,s in enumerate(j['seeds']):
        core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    st=exported(core)
    for k,name in enumerate(names):
        obj=st['rigid_object'][name]
        obj['root_pose'].copy_(torch.as_tensor(pose[:,k,:7],device=core.device))
        obj['root_pose'][:,:3]+=core.scene.env_origins
        obj['root_velocity'].zero_()
    robot=st['articulation']['robot']
    robot['joint_position'].copy_(torch.as_tensor(q,device=core.device))
    robot['joint_velocity'].zero_()
    core.scene.reset_to(st)
    core.scene.articulations['robot'].set_joint_position_target_index(target=robot['joint_position'])
    core.scene.write_data_to_sim();core.sim.forward()
    core.episode_length_buf.fill_(300)
    save(d/'config.json',dict(job=j,objects=names,joint=cfg['joint_names'],body=core.scene.articulations['robot'].body_names))
    before=sequence(core,env,policy,cmd[300:370],names)
    np.savez_compressed(d/'before.npz',**before)
    fork=Fork(core,d)
    for k in j['branches']:
        fork.restore(k)
        y,flags=change(k,cmd,np.zeros((45,len(q),3)))
        res=sequence(core,env,policy,y,names)
        print(k,'resets',res['done'].sum(),time.ctime(),flush=True)
        np.savez_compressed(d/(k+'_roll.npz'),cmd=y,flags=flags,**res)
