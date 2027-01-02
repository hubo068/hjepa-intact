"""Single, externally timed red-brick displacement. Keep both policy paths unchanged."""
import json
import os
from unittest.mock import patch

import hl_record
import net_record

KEY = "v057_shift"
EVENT = dict(step=26, name="red_brick", delta_m=[0.,.030,0.])
JOBS = {"c":hl_record.JOB, "r12":net_record.JOB}
SCHEDULE = dict(EVENT, C=JOBS["c"], R12=JOBS["r12"])


def move(core):
    """Absolute world pose update only, using the same API as trial54.shift."""
    import torch
    from fork56 import as_tensor

    assert core.num_envs == 1
    brick = core.scene.rigid_objects[EVENT["name"]]
    pose = as_tensor(brick.data.root_pose_w).clone()
    assert pose.shape == (1,7) and torch.isfinite(pose).all()
    before = pose[0].tolist()
    pose[0,1] += EVENT["delta_m"][1]
    target = pose[0].tolist()
    ids = torch.tensor([0], device=core.device, dtype=torch.int32)
    if hasattr(brick,"write_root_pose_to_sim_index"):
        brick.write_root_pose_to_sim_index(root_pose=pose,env_ids=ids)
    else:
        brick.write_root_pose_to_sim(pose,env_ids=ids)
    return dict(EVENT,before=before,requested=target)


def inject(sim,out,record,policy):
    step = sim.step
    count = 0

    def advance(action):
        nonlocal count
        count += 1
        if count == EVENT["step"]:
            item = move(sim.unwrapped)
            with (out/"shift.json").open("x") as f:
                json.dump(item,f,allow_nan=False)
            print("SHIFT",json.dumps(item),flush=True)
        return step(action)

    with patch.object(sim,"step",advance):
        record(sim,policy,out)
    assert count == hl_record.STEPS and (out/"shift.json").is_file()


def main():
    assert os.environ["HJ_RUN_ID"] == KEY
    stage = os.environ["HJ_TASK_ID"]
    assert stage in JOBS
    # net_record.record calls hl_record.record after setting up the frozen actor.
    original = hl_record.record

    def hooked(sim,policy,out):
        assert hl_record.JOB == JOBS[stage]
        inject(sim,out,original,policy)

    with patch.object(hl_record,"record",hooked):
        (hl_record if stage == "c" else net_record).main()


if __name__ == "__main__":
    main()
