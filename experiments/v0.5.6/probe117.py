"""Restrict jobs to their frozen ranks and keep device 3 outside the simulation."""
import json
import os
from pathlib import Path
from unittest.mock import patch

def panels():
    project=Path(os.environ.get("PROJECT",Path(__file__).resolve().parents[1]))
    with (project/"logs/v056_feedback116_authorized.json").open() as f:
        approval=json.load(f)
    batches={520:1,840:2,1160:3}[approval["episodes"]]
    assert approval["withheld"]==[3] and approval["max_gpus"]==3
    return {"v056_roots117":(batches,batches),"v056_dev117":(20,3),"v056_pair118":(32*batches,3)}


def indices(stage):
    count, width = panels()[stage]
    return [list(range(rank, count, width)) for rank in range(width)]


def jobs(stage, rank):
    count, width = panels()[stage]
    assert 0 <= rank < width
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(map(str,range(width)))
    with (Path(os.environ["PROJECT"])/"runs"/stage/"schedule.json").open() as f:
        records = json.load(f)
    assert len(records) == count == len({j["run"] for j in records})
    assert all(j["run"].startswith(stage+"_") and len(set(j["seeds"]))==len(j["seeds"])==10
               for j in records)
    return [records[i] for i in indices(stage)[rank]]


def evaluate():
    import probe68
    import schedule68

    class Launcher(probe68.AppLauncher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            import deploy68
            from live117 import Actor
            import vision100
            deploy68.Tap = Actor
            execute = deploy68.execute

            def with_vision(env,policy,d,j,task,dino):
                assert j["fallback"] is True and j["use"] == "one" and not j["recovery"]
                with vision100.installed(d, True):
                    return execute(env,policy,d,j,task,dino)

            deploy68.execute=with_vision

    with patch.object(probe68, "AppLauncher", Launcher), patch.object(schedule68, "panel", jobs):
        probe68.main()


if __name__ == "__main__":
    stage = os.environ["STAGE68"]
    rank = int(os.environ["RANK66"])
    assigned = jobs(stage,rank)
    print("VISIBLE",os.environ["CUDA_VISIBLE_DEVICES"], "RANK",rank,
          "ASSIGNED",[j["run"] for j in assigned],flush=True)
    if stage == "v056_roots117":
        import probe72
        with patch.object(probe72,"jobs",jobs):
            probe72.main()
    else:
        evaluate()
