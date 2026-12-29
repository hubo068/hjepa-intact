"""Use a single official simulator instance per GPU for consecutive paired batches.
bench51.run resets, reseeds every slot, and rebuilds all trackers and workers each time.
"""
import argparse,sys,os,json,gc,contextlib,time,traceback
from pathlib import Path
import faulthandler
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
args.enable_cameras=True
app=AppLauncher(args).app

import torch
from maniparena_sim.environment.registry import bootstrap_arena_registry
bootstrap_arena_registry()
from maniparena_sim.environment.builder import build_eval_gym_env
from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy,RobotPolicyConfig

root=Path(os.environ['PROJECT'])
sys.path.insert(0,str(root/'src'))


import numpy as np
from study51 import save,digest
import importlib

from fork56 import exported
from bench57 import run
lane=os.environ['RUN']
plan=json.loads((root/'logs'/(lane+'_start.json')).read_text())
size=plan['num']
task=plan['task']
env=build_eval_gym_env(task,dict(enable_cameras=True,enable_recording=False,num_envs=size,
        policy_config=dict(instruction=task)),headless=True,device=args.device).gym_env

class RigidAnchor:
    def __init__(self,env,spec,path):
        self.env=env
        self.core=env.unwrapped
        self.path=path
        self.idx=0
        src=root/'runs'/spec['reference']
        assert digest(src/'state.npz')==spec['sha']
        conf=json.loads((src/'config.json').read_text())
        assert conf['job']['seeds']==spec['job']['seeds']
        assert set(conf['objects'])==set(self.core.scene.rigid_objects)
        with np.load(src/'state.npz') as z:
            assert not z['done'][:20].any()
            self.poses={k:z['objects'][19,:,v,:7] for v,k in enumerate(conf['objects'])}
    @property
    def unwrapped(self):return self
    def __getattr__(self,key):return getattr(self.core,key)
    def step(self,a):return self.env.step(a)
    def reset(self,**kw):
        if not kw:return self.env.reset()
        c=self.core
        obs,info=c.reset(**kw)
        self.idx+=1
        if self.idx==size:
            st=exported(c)
            for k,obj in st['rigid_object'].items():
                v=obj['root_pose']
                v.copy_(torch.as_tensor(self.poses[k],device=v.device,dtype=v.dtype))
                v[:,:3]+=c.scene.env_origins
                obj['root_velocity'].zero_()
            c.scene.reset_to(st)
            c.scene.write_data_to_sim()
            c.sim.forward()
            c.sim.render()
            obs=c.observation_manager.compute(update_history=False)
            check=exported(c)
            diff={k:float((v['root_pose']-st['rigid_object'][k]['root_pose']).abs().max().item())
                  for k,v in check['rigid_object'].items()}
            print('POSE_RESTORE',diff,flush=True)
            save(self.path/'anchor.json',dict(spec=spec,abs_max=diff))
            assert max(diff.values())<1.e-4
        return obs,info
try:
    for spec in plan['sequence']:
        j=spec['job'];name=spec['name']
        d=root/'runs'/name
        d.mkdir()
        os.environ.update(RUN=name,CROSS43='bench50',SEEDS44=','.join(map(str,j['seeds'])),
                          VAR44='Joint',CASES44='clean',CAMERA_CHECK='1',BATCH43=str(size))
        print('START',name,time.ctime(),flush=True)
        flag=root/'logs'/(name+'.exit')
        with (root/'logs'/(name+'.log')).open('x') as stream:
            try:
                with contextlib.redirect_stdout(stream),torch.inference_mode():
                    policy=RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,
                        action_chunk_length=5,interpolation_multiplier=1))
                    run(RigidAnchor(env,spec,d),policy,d,j,task)
                    del policy
                flag.write_text('0\n')
            except Exception:
                traceback.print_exc(file=stream)
                flag.write_text('1\n')
                print('FAIL',name,flush=True)
                raise
        gc.collect();torch.cuda.empty_cache()
        print('END',name,time.ctime(),flush=True)
finally:
    env.close()
    app.close()
