"""Isolated sort_blocks simulation, quiet shutdown after one historical panel."""
import argparse, os, sys, time, json
from pathlib import Path
from isaaclab.app import AppLauncher

cli=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(cli)
args=cli.parse_args()
args.enable_cameras=True
app=AppLauncher(args).app
import torch
from maniparena_sim.environment.registry import bootstrap_arena_registry
bootstrap_arena_registry()
from maniparena_sim.environment.builder import build_eval_gym_env
from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy,RobotPolicyConfig

root=Path(os.environ['PROJECT'])
sys.path.insert(0,str(root/'src'))
name=os.environ['RUN']
d=root/'runs'/name
task='sort_blocks'
sim=build_eval_gym_env(task,dict(enable_cameras=True,enable_recording=False,num_envs=10,
    policy_config=dict(instruction=task)),headless=True,device=args.device).gym_env
try:
    policy=RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,
                  action_chunk_length=5,interpolation_multiplier=1))
    print('READY SLIP',name,time.ctime(),flush=True)
    for _ in range(160):
        if (root/'src/slipruns59.py').exists():break
        time.sleep(2)
    import traceback, importlib
    os.environ.update(CROSS43='bench50',VAR44='Joint',CASES44='clean',
                      CAMERA_CHECK='1',BATCH43='10')
    for attempt in range(3):
        try:
            src=root/'src/slipruns59.py'
            version=src.stat().st_mtime_ns
            sys.modules.pop('slipruns59',None)
            importlib.invalidate_caches()
            from slipruns59 import run
            with torch.inference_mode():run(sim,policy,d,int(name.split('_')[2][-1]))
            (d/'finished').write_text('ok')
            print('DONE SLIP',name,time.ctime(),flush=True)
            break
        except Exception:
            traceback.print_exc()
            print('FAILED',time.ctime(),flush=True)
            if attempt==2:break
            for _ in range(90):
                if src.stat().st_mtime_ns!=version:break
                time.sleep(2)
            else:break
            d=root/'runs'/(name+'_retry'+str(attempt))
            d.mkdir()
finally:
    sim.close()
    app.close()
