"""One fresh Isaac process per task, no changes to the installed environment."""
import argparse
import contextlib
import gc
import os
from pathlib import Path
import sys


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    rank = int(os.environ["RANK66"])
    stage = os.environ["MT128_STAGE"]
    run = os.environ["HJ_RUN_ID"]
    if (rank not in range(3) or args.device != "cuda:"+str(rank) or
            os.environ["CUDA_VISIBLE_DEVICES"]!="0,1,2" or os.environ["HJ_TASK_ID"]!="evaluate"):
        raise RuntimeError("wrong device rank or workflow")
    root = Path(os.environ["PROJECT"])
    app = AppLauncher(args).app
    env = None
    try:
        import torch
        from maniparena_sim.environment.registry import bootstrap_arena_registry
        bootstrap_arena_registry()
        from maniparena_sim.environment.builder import build_eval_gym_env
        from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy, RobotPolicyConfig
        sys.path.insert(0,str(root/"src"))
        import mt128live as live
        from isolate65 import isolate
        isolate()
        live.require(live.STAGES[stage]==run,"stage mismatch")
        all_jobs = live.T.read(root/"runs"/run/"schedule.json")
        live.require(all_jobs==live.jobs(stage,root/live.OUT),"frozen jobs mismatch")
        rows = [j for j in all_jobs if j["task_id"]==rank]
        task = live.TASKS[rank]
        if task=="buttons_contact":
            from fixsensor57 import install
            install()
        os.environ.update(CROSS43="bench50", VAR44="Joint", CASES44="clean",
                          CAMERA_CHECK="1", BATCH43=str(live.N))
        env = build_eval_gym_env(task,dict(enable_cameras=True,enable_recording=False,
            num_envs=live.N,policy_config=dict(instruction=task)),headless=True,device=args.device).gym_env
        dino = torch.jit.load(str(root/"cache/v055c/dino65.pt"),map_location=args.device).eval()
        for j in rows:
            name = j["run"]
            os.environ.update(RUN=name,SEEDS44=",".join(map(str,j["seeds"])))
            d = root/"runs"/name
            d.mkdir()
            print("START",name,flush=True)
            status = 1
            try:
                with (root/"logs"/(name+".log")).open("x") as log, \
                        contextlib.redirect_stdout(log), torch.inference_mode():
                    cfg = RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,
                                            action_chunk_length=5,interpolation_multiplier=1)
                    live.execute(env,RobotClosedloopPolicy(cfg),d,j,dino)
                status = 0
            finally:
                with (root/"logs"/(name+".exit")).open("x") as f:
                    print(status,file=f)
            print("DONE",name,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__=="__main__":
    main()
