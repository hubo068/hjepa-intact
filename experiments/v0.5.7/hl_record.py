"""One new episode of frozen C. Sample after every environment step, not every packet."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

SEED = 182507980
JOB = dict(seeds=[SEED], packets=118, variant="C", task="sort_blocks", camera="camera_front")
STEPS = 5 * JOB["packets"]


def frame_name(step):
    if not 1 <= step <= STEPS:
        raise ValueError(step)
    return f"front/{step:04d}.jpg"


def record(sim, policy, out):
    import numpy as np
    import torch
    import cv2
    from bench58 import armstate, check_packet, execute, interpolate, observe, project, sense
    from hl_policy import Controller

    cv2.setNumThreads(1)
    core = sim.unwrapped
    assert core.num_envs == 1 and core.max_episode_length == 600
    sim.reset()
    obs, _ = core.reset(seed=SEED, env_ids=torch.tensor([0], device=core.device, dtype=torch.int32))
    start = armstate(obs, 1)
    home = start.copy()
    home[:, [6,13]] = 4.5
    warm = np.hstack([interpolate(a,b,20) for a,b in zip(start.reshape(2,7),home.reshape(2,7))])
    names = list(core.scene.rigid_objects)
    cfg = dict(body=core.scene.articulations["robot"].body_names, job=JOB, task=JOB["task"],
               objects=names, home=home.tolist(), start=start.tolist(), dt=float(core.step_dt),
               limit=int(core.max_episode_length))
    (out/"config.json").write_text(json.dumps(cfg))
    ctl = Controller(out, JOB, home, cfg["dt"], "3")
    # Preserve the V057 scoring window after the native success condition first fires.
    tm = core.termination_manager
    term = tm.get_term_cfg("success")
    original = term.func
    hits = []

    def watch(en, **kw):
        result = original(en, **kw)
        hits.append(result.cpu().numpy().copy())
        return torch.zeros_like(result)

    term.func = watch
    tm.set_term_cfg("success",term)
    last = start.copy()
    samples = []
    (out/"front").mkdir()
    try:
        frame = sense(obs,policy,0)
        with (out/"trace.jsonl").open("x") as stream:
            for q in range(JOB["packets"]):
                pred, rows = ctl.act(q,[frame[:3]],last.copy())
                if q < 4:
                    request = warm[q*5:q*5+5]
                    cmd, flags = request, []
                else:
                    request = pred[0]
                    cmd, flags = project(last[0],request)
                check_packet(cmd)
                last[0] = cmd[-1]
                print(json.dumps(dict(q=q,i=0,obs=frame[0].tolist(),safe=flags,meta=rows[0]),
                                 allow_nan=False),file=stream,flush=True)
                actions = execute(core,policy,[cmd])
                assert len(actions) == 5
                for h, action in enumerate(actions):
                    step = q*5+h+1
                    obs,_,done,timeout,_ = sim.step(action)
                    frame = sense(obs,policy,0)
                    assert frame[1][0].shape == (720,1280,3)
                    with (out/frame_name(step)).open("xb") as camera:
                        camera.write(frame[3][0])
                    sample = observe(core,obs,names)
                    sample.update(commands=cmd[h:h+1].copy(), request=request[h:h+1].copy(),
                                  done=torch.stack([done,timeout],1).cpu().numpy().copy())
                    samples.append(sample)
                    if step % 50 == 0 or step == STEPS:
                        print("RECORDED",step,flush=True)
    finally:
        term.func = original
        tm.set_term_cfg("success",term)
        ctl.close()
    assert len(samples) == len(hits) == len(sim.native) == STEPS
    raw = {k:np.stack([s[k] for s in samples]) for k in samples[0]}
    raw["success"] = np.stack(hits)
    sent = np.stack(policy.sent).reshape(STEPS,1,14)
    np.testing.assert_array_equal(sent,raw["commands"])
    np.savez_compressed(out/"state.npz", **raw)
    np.savez_compressed(out/"tx62.npz", command_sent=sent, native_action=torch.stack(sim.native).cpu().numpy())


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    root = Path(os.environ["PROJECT"])
    out = Path(os.environ["HJ_TASK_DIR"])
    assert args.device == "cuda:3" and json.loads(Path(os.environ["HL_SCHEDULE"]).read_text()) == JOB
    app = AppLauncher(args).app
    env = None
    try:
        import torch
        from maniparena_sim.environment.registry import bootstrap_arena_registry
        bootstrap_arena_registry()
        from maniparena_sim.environment.builder import build_eval_gym_env
        from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy, RobotPolicyConfig
        sys.path.insert(0,str(root/"src"))
        from baseline62 import StepTap, PolicyTap
        from isolate65 import isolate
        isolate()
        env = build_eval_gym_env(JOB["task"], dict(enable_cameras=True,enable_recording=False,
              num_envs=1,policy_config=dict(instruction=JOB["task"])),headless=True,device=args.device).gym_env
        os.environ.update(CROSS43="bench50",VAR44="Joint",CASES44="clean",CAMERA_CHECK="1",
                          BATCH43="1",RUN="v057_hl_movie",SEEDS44=str(SEED))

        def reject(*args,**kwargs):
            raise RuntimeError("No neural weights in the recording")

        with torch.inference_mode(), patch.object(torch,"load",reject), patch.object(torch.jit,"load",reject):
            policy = RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,
                       action_horizon=5,action_chunk_length=5,interpolation_multiplier=1))
            record(StepTap(env),PolicyTap(policy),out)
        (out/"hl_complete.json").write_text(json.dumps(dict(job=JOB,frames=STEPS,gpu=3)))
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
