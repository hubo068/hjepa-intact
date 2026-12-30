"""Pilot, corrective demonstrations, and sealed evaluations in the same Isaac interface."""
import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher


def main():
    parser=argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    args.enable_cameras=True
    app=AppLauncher(args).app
    env=None
    try:
        import torch
        from maniparena_sim.environment.registry import bootstrap_arena_registry
        bootstrap_arena_registry()
        from maniparena_sim.environment.builder import build_eval_gym_env
        from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy,RobotPolicyConfig
        root=Path(os.environ["PROJECT"])
        rank=int(os.environ["RANK66"])
        sys.path.insert(0,str(root/"src"))
        import baseline62 as baseline
        import schedule68 as screen
        from isolate65 import isolate
        from deploy68 import execute
        isolate()
        panel=screen.panel(os.environ["STAGE68"],rank)
        size,task=10,"sort_blocks"
        env=build_eval_gym_env(task,dict(enable_cameras=True,enable_recording=False,num_envs=size,
                policy_config=dict(instruction=task)),headless=True,device=args.device).gym_env
        os.environ.update(CROSS43="bench50",VAR44="Joint",CASES44="clean",
                          CAMERA_CHECK="1",BATCH43=str(size))
        dino=torch.jit.load(str(root/"cache/v055c/dino65.pt"),map_location=args.device).eval()
        for job in panel:
            if screen.finished(job):continue
            seeds=job["seeds"]
            name=job["run"]
            os.environ.update(RUN=name,SEEDS44=",".join(map(str,seeds)))
            d=root/"runs"/name
            d.mkdir()
            baseline.save(root/"logs"/(name+".json"),job)
            print("START",name,flush=True)
            status=1
            try:
                with (root/"logs"/(name+".log")).open("x") as stream:
                    with contextlib.redirect_stdout(stream),torch.inference_mode():
                        policy=RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,
                            action_horizon=5,action_chunk_length=5,interpolation_multiplier=1))
                        execute(env,policy,d,job,task,dino)
                status=0
            except Exception:
                traceback.print_exc()
                raise
            finally:
                with (root/"logs"/(name+".exit")).open("x") as f:
                    print(status,file=f)
            print("DONE",name,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__=="__main__":
    main()
