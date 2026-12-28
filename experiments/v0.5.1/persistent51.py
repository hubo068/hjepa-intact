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
from bench51 import run

jobs=json.loads(Path(os.environ['LANE_JOB']).read_text())
size=len(jobs[0]['seeds'])
assert all(len(j['seeds'])==size for j in jobs)
env=build_eval_gym_env('sort_blocks',dict(enable_cameras=True,enable_recording=False,
    num_envs=size,policy_config=dict(instruction='sort the blocks')),headless=True,device=args.device).gym_env
try:
    for j in jobs:
        name=j['name']
        assert name.replace('_','').isalnum() and str(j['gpu'])==args.device.split(':')[-1]
        os.environ.update(RUN=name,CROSS43='bench50',SEEDS44=','.join(map(str,j['seeds'])),
                          VAR44=j['method'],CASES44='clean',CAMERA_CHECK='1',BATCH43=str(size))
        d=root/'runs'/name
        d.mkdir()
        print('BEGIN',time.ctime(),name,j['seeds'],flush=True)
        log=root/'logs'/(name+'.log')
        flag=root/'logs'/(name+'.exit')
        with log.open('x') as stream:
            try:
                policy=RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,
                    action_chunk_length=5,interpolation_multiplier=1))
                with contextlib.redirect_stdout(stream),torch.inference_mode():
                    run(env,policy,d,j)
                assert (d/'brick_xyz.npy').is_file()
                del policy
            except BaseException:
                traceback.print_exc(file=stream)
                flag.write_text('1\n')
                raise
        flag.write_text('0\n')
        gc.collect()
        torch.cuda.empty_cache()
        print('END',time.ctime(),name,flush=True)
finally:
    env.close()
    app.close()
