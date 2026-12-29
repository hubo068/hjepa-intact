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
task=os.environ['TASK57']
size=int(os.environ['SIZE57'])
lane=os.environ['RUN']
print('LAUNCH',task,size,lane,flush=True)
from fixsensor57 import install
install()
env=build_eval_gym_env(task,dict(enable_cameras=True,enable_recording=False,
    num_envs=size,policy_config=dict(instruction=task)),headless=True,device=args.device).gym_env
try:
    for num in range(35):
        key=f'{lane}_{num:02}'
        request=root/'logs'/(key+'.json')
        print('WAIT',time.ctime(),key,flush=True)
        for _ in range(2100):
            if request.exists():break
            if (root/'logs'/(lane+'_stop')).is_file():break
            time.sleep(2)
        if not request.exists():break
        j=json.loads(request.read_text())
        if j['mode']=='stop':break
        name=key+'_'+j['mode']
        assert name.replace('_','').isalnum() and len(j['seeds'])==size
        d=root/'runs'/name
        d.mkdir()
        os.environ.update(RUN=name,CROSS43='bench50',SEEDS44=','.join(map(str,j['seeds'])),
                       VAR44='Joint',CASES44='clean',CAMERA_CHECK='1',BATCH43=str(size))
        print('START',name,time.ctime(),flush=True)
        flag=root/'logs'/(name+'.exit')
        with (root/'logs'/(name+'.log')).open('x') as stream:
            try:
                with contextlib.redirect_stdout(stream),torch.inference_mode():
                    importlib.invalidate_caches()
                    for mod in list(sys.modules):
                        if mod.endswith('57') and mod!='probe57' and getattr(sys.modules[mod],'__file__','') and str(root/'src') in str(sys.modules[mod].__file__):
                            del sys.modules[mod]
                    from bench57 import run
                    policy=RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,
                        action_chunk_length=5,interpolation_multiplier=1))
                    run(env,policy,d,j,task)
                    del policy
                flag.write_text('0\n')
            except Exception:
                traceback.print_exc(file=stream)
                flag.write_text('1\n')
                print('FAIL',key,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        print('END',name,time.ctime(),flush=True)
finally:
    env.close()
    app.close()
