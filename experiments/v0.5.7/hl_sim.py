"""Foreground sort_blocks panels. Torch is used only by Isaac and tensor I/O."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from unittest.mock import patch


def jobs(schedule, out):
    items = json.loads(schedule.read_text(encoding="utf8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Empty schedule")
    seen = set()
    for row in items:
        name, seeds = row["name"], row["seeds"]
        if (not re.fullmatch(r"[A-Za-z0-9_]+", name) or name in seen
                or (out/name).exists() or len(seeds) != 10
                or not all(type(x) is int for x in seeds) or len(set(seeds)) != 10):
            raise ValueError(f"Invalid or existing panel {name}")
        if row["mode"] == "sort":
            if not row["variant"] or not re.fullmatch(r"[A-Za-z0-9_]+", row["anchor"]):
                raise ValueError("Missing variant or invalid capture name")
            if "anchor_path" in row and not Path(row["anchor_path"]).is_absolute():
                raise ValueError("External capture needs an absolute path")
        elif row["mode"] != "capture":
            raise ValueError("Invalid job mode")
        seen.add(name)
    return items


def run_panel(env, policy, d, row):
    import numpy as np
    import torch
    import bench58
    import hl_policy
    from baseline62 import PolicyTap, StepTap, digest

    capture = row["mode"] == "capture"
    j = dict(row, packets=4 if capture else 118, extend=True, clearance=False)
    if not capture:
        src = Path(row["anchor_path"]) if "anchor_path" in row else d.parent/row["anchor"]
        anchor = json.loads((src/"config.json").read_text())["job"]
        if anchor["mode"] != "capture" or anchor["seeds"] != row["seeds"]:
            raise ValueError("Wrong capture or seed order")
        j.update(anchor=row.get("anchor_path", row["anchor"]), fork_sha=digest(src/"fork.npz"),
                 state_sha=digest(src/"state.npz"), tx_sha=digest(src/"tx62.npz"))

    sim, tap = StepTap(env), PolicyTap(policy)
    # bench58 imports controller58 only for a sort. Never instantiate its actor.
    # Isolate the control path without undoing unrelated lazy imports by Isaac.
    def reject_model(*args, **kwargs):
        raise RuntimeError("A neural model was requested during a non-neural trial")
    sys.modules["controller58"] = hl_policy
    with patch.object(torch, "load", reject_model), patch.object(torch.jit, "load", reject_model):
        bench58.run(sim, tap, d, j, "sort_blocks")

    sent = np.stack(tap.sent).reshape(-1, 10, 5, 14).transpose(0, 2, 1, 3).reshape(-1, 10, 14)
    native = torch.stack(sim.native).cpu().numpy()
    if not capture:
        if digest(src/"tx62.npz") != j["tx_sha"]:
            raise ValueError("Capture transmissions changed")
        with np.load(src/"tx62.npz", allow_pickle=False) as prior:
            sent = np.concatenate([prior["command_sent"], sent])
            native = np.concatenate([prior["native_action"], native])
    steps = j["packets"]*5
    if (sent.shape != (steps, 10, 14) or native.shape != (steps, 10, 16)
            or not np.isfinite(sent).all() or not np.isfinite(native).all()):
        raise ValueError(f"Invalid transmissions {sent.shape} {native.shape}")
    with (d/"tx62.npz").open("xb") as f:
        np.savez_compressed(f, command_sent=sent, native_action=native)
    with np.load(d/"state.npz", allow_pickle=False) as state:
        np.testing.assert_array_equal(sent, state["commands"])


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    root, out = Path(os.environ["PROJECT"]), Path(os.environ["HJ_TASK_DIR"])
    schedule = Path(os.environ["HL_SCHEDULE"])
    panels = jobs(schedule, out)
    app = AppLauncher(args).app
    env = None
    try:
        import torch
        from maniparena_sim.environment.registry import bootstrap_arena_registry
        bootstrap_arena_registry()
        from maniparena_sim.environment.builder import build_eval_gym_env
        from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy, RobotPolicyConfig
        sys.path.insert(0, str(root/"src"))
        from baseline62 import save, digest
        from isolate65 import isolate
        isolate()
        env = build_eval_gym_env("sort_blocks", dict(enable_cameras=True, enable_recording=False,
            num_envs=10, policy_config=dict(instruction="sort_blocks")),
            headless=True, device=args.device).gym_env
        os.environ.update(CROSS43="bench50", VAR44="Joint", CASES44="clean",
                          CAMERA_CHECK="1", BATCH43="10")
        receipts = []
        for row in panels:
            name = row["name"]
            os.environ.update(RUN=name, SEEDS44=",".join(map(str, row["seeds"])))
            d = out/name
            d.mkdir()
            print("START", name, flush=True)
            started = time.monotonic()
            status = "failed"
            try:
                with torch.inference_mode():
                    policy = RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,
                        action_horizon=5, action_chunk_length=5, interpolation_multiplier=1))
                    run_panel(env, policy, d, row)
                status = "done"
            finally:
                record = dict(name=name, seconds=time.monotonic()-started, status=status)
                save(d/"elapsed.json", record)
                print("END", record, flush=True)
            receipts.append(record)
            gc.collect()
            torch.cuda.empty_cache()
        save(out/"hl_complete.json", dict(gpu=os.environ["GPU43"], jobs=receipts,
                                           schedule_sha=digest(schedule)))
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
