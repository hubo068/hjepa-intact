"""Use a single official simulator instance per GPU for consecutive paired batches.
bench59.run resets, reseeds every slot, and rebuilds all trackers and workers each time.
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
from bench57 import armstate
lane=os.environ['RUN']
plan=json.loads((root/'logs'/(lane+'_start.json')).read_text())
size=plan['num']
task=plan['task']
env=build_eval_gym_env(task,dict(enable_cameras=True,enable_recording=False,num_envs=size,
        policy_config=dict(instruction=task)),headless=True,device=args.device).gym_env


def json_file(p):return json.loads(p.read_text())
def policy():
    return RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,
                        action_chunk_length=5,interpolation_multiplier=1))

os.environ.update(CROSS43='bench50',VAR44='Joint',CASES44='clean',
                  CAMERA_CHECK='1',BATCH43=str(size))
try:
    for k in range(48):
        req=root/'logs'/f'{lane}_{k:02d}.json'
        print('READY',req.name,time.ctime(),flush=True)
        for _ in range(1800):
            if req.exists():break
            time.sleep(2)
        if not req.exists():break
        j=json_file(req)
        if j['mode']=='stop':break
        name=req.stem+'_'+j['mode']
        assert j['mode'] in ('capture','sort') and len(j['seeds'])==size
        d=root/'runs'/name
        d.mkdir()
        os.environ.update(RUN=name,SEEDS44=','.join(map(str,j['seeds'])))
        flag=root/'logs'/(name+'.exit')
        print('START',name,time.ctime(),flush=True)
        with (root/'logs'/(name+'.log')).open('x') as stream:
          try:
            with contextlib.redirect_stdout(stream),torch.inference_mode():
                for mod in list(sys.modules):
                    if mod.endswith('60') and str(root/'src') in str(getattr(sys.modules[mod],'__file__','')):
                        del sys.modules[mod]
                importlib.invalidate_caches()
                program={'crossing':'crossing60','clear':'detour60'}.get(j.get('op'),'bench60')
                importlib.import_module(program).run(env,policy(),d,j,task)
            flag.write_text('0\n')
          except Exception:
            traceback.print_exc(file=stream)
            flag.write_text('1\n')
            print('FAIL',name,time.ctime(),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        print('END',name,time.ctime(),flush=True)
finally:
    env.close()
    app.close()
