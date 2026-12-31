"""Assign the original panels to two or three ranks without changing their contents."""
import json
import os
from pathlib import Path
from unittest.mock import patch


def jobs(stage,rank):
    count, width = {"v056_roots108":(2,2), "v056_pair109":(16,3)}[stage]
    assert 0 <= rank < width
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(map(str,range(width)))
    with (Path(os.environ["PROJECT"])/"runs"/stage/"schedule.json").open() as f:
        records=json.load(f)
    assert len(records)==count and len({j["run"] for j in records})==count
    return records[rank::width]


if __name__ == "__main__":
    stage=os.environ["STAGE68"]
    rank=int(os.environ["RANK66"])
    assigned=jobs(stage,rank)
    print("VISIBLE",os.environ["CUDA_VISIBLE_DEVICES"], "RANK",rank,
          "ASSIGNED",[j["run"] for j in assigned],flush=True)
    if stage=="v056_roots108":
        import probe72 as module
    else:
        import probe108 as module
    with patch.object(module,"jobs",jobs):
        module.main()
