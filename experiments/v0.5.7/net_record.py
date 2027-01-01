"""One R12 rollout on the V057 camera clock. No truth or other rollout in act()."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import hl_record as base

SEED, STEPS = base.SEED, base.STEPS
DINO = "cache/v055c/dino65.pt"
JOB = dict(base.JOB, variant="R12", training=3072, policy="R12", key="R12_3072",
           dir="v056_fit112", use="one", recovery=False, fallback=True, extend=True, mode="sort",
           weights="3c226dc50e95bc29167444f0e940e5d5b3480c3852dc4c843851171b1922b3ae")
FIELDS = ("ids", "skills", "goals", "robot", "prev", "views")


def wrist_name(q, side):
    if not (4 <= q < JOB["packets"] and side in (1,2)):
        raise ValueError((q, side))
    return f"wrist/{5*q:04d}_{side}.jpg"


def inputs(data, device):
    import torch
    return {k:torch.as_tensor(data[k],device=device,
            dtype=torch.long if k in ("ids","skills") else torch.float32) for k in FIELDS}


def metadata(q, targets, goals):
    flags = list(map(bool, targets))
    row = dict(targets=flags)
    if q in (4,32,60):
        c = (q-4)//28
        xy = goals[int(c != 1)]
        row["dispatch"] = dict(q=q, color=c, pick=xy[:2].tolist() if flags[c] else None,
                               paper=xy[2:].tolist() if flags[c] else None)
    return row


def record(sim, tapped, out, dino):
    import numpy as np
    import bench58
    import hl_policy
    import live113
    import sensor65
    import vision100

    device = sim.unwrapped.device
    actor = live113.Actor(JOB,device)
    memory = vision100.Vision(JOB["fallback"])
    measured, records = [], []
    observe = bench58.observe
    (out/"wrist").mkdir()

    def track(*args, **kwargs):
        row = observe(*args, **kwargs)
        measured.append(row["arm"].copy())
        return row

    class Deployed:
        def __init__(self,folder,job,home,dt,gpu):
            assert folder == out and job == JOB and abs(dt-1/30) < 1.e-7 and gpu == "3"

        def act(self,q,frames,last):
            import base64
            now = time.monotonic()
            assert len(frames) == 1 and len(measured) == q*5 and len(tapped.sent) == q
            pose, rgb, encoded = frames[0]
            ids, skills, goals = memory.step(q, rgb[0])
            meta = metadata(q, memory.targets, goals)
            if q < 4:
                return np.zeros((1,5,14)), [meta]
            previous = tapped.sent[-1][None]
            np.testing.assert_allclose(previous[:,-1], last, atol=1.e-7, rtol=0.)
            np.testing.assert_allclose(measured[-1][0], pose, atol=1.e-6, rtol=0.)
            robot, prev = sensor65.measurements(np.stack(measured[-5:],1), previous)
            views = sensor65.visual(dino, [sensor65.small(im) for im in rgb], device)
            data = dict(ids=ids[None], skills=skills[None], goals=goals[None],
                        robot=robot, prev=prev, views=views)
            x = inputs(data,device)
            raw = actor(**x)[0].cpu().numpy()
            ref = actor.reference(x["ids"],x["goals"]).cpu().numpy()
            command = sensor65.wrist(raw)
            assert command.shape == (1,5,14) and np.isfinite(command).all()
            meta["us"] = (time.monotonic()-now)*1.e6
            records.append(dict(**data,raw=raw,affine=ref))
            for side in (1,2):
                with (out/wrist_name(q,side)).open("xb") as camera:
                    camera.write(base64.b64decode(encoded[side]))
            return command, [meta]

        def close(self):
            pass

    with patch.object(base,"JOB",JOB), patch.object(bench58,"observe",track), \
         patch.object(hl_policy,"Controller",Deployed):
        base.record(sim,tapped,out)
    assert len(records) == 114
    np.savez_compressed(out/"network.npz",**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
    (out/"vision100.json").write_text(json.dumps(memory.record(), allow_nan=False))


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
                          BATCH43="1",RUN="v057_net_movie",SEEDS44=str(SEED))

        torch.set_num_threads(1)
        with torch.inference_mode():
            dino = torch.jit.load(str(root/DINO), map_location=args.device).eval()
            policy = RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,
                       action_horizon=5,action_chunk_length=5,interpolation_multiplier=1))
            record(StepTap(env),PolicyTap(policy),out,dino)
        (out/"hl_complete.json").write_text(json.dumps(dict(job=JOB,frames=STEPS,gpu=3)))
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
