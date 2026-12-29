"""Exploratory full-episode regression on the old panel, no new test layouts."""
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch

from study59 import L, D, digest, save


def run(env, policy, d, j, task):
    import bench59
    import retryplus59
    from settle59 import variant

    assert j["split"] == "regression" and j["early_green"] and j["plus"]
    earlier = variant("early")
    ordinary = retryplus59.Retry

    def choose(q, u, c, *args):
        return (earlier if c == 2 else ordinary)(q, u, c, *args)

    with patch.object(retryplus59, "Retry", choose):
        return bench59.run(env, policy, d, j, task)


def launch(g):
    assert g in (2, 3)
    tag = f"v054c_reg{g}"
    panel = json.loads((L / "v054c_revision.json").read_text())["study"][0]["job"]
    assert panel["plus"] and panel["recover"] and not panel["fault"]
    assert digest(D / panel["anchor"] / "fork.npz") == panel["fork_sha"]
    order = (False, True) if g == 2 else (True, False)
    save(L / (tag + "_start.json"), dict(time=time.ctime(), gpu=g, num=10,
         task="sort_blocks", early=order, source=digest("src/settle59.py")))
    for k, enabled in enumerate(order):
        save(L / f"{tag}_{k:02d}.json", dict(panel, split="regression", early_green=enabled))
    save(L / f"{tag}_02.json", dict(mode="stop"))
    with (L / (tag + ".launcher")).open("x") as log:
        subprocess.run(["bash", "src/launch59.sh"], env=dict(os.environ, GPU43=str(g), RUN=tag),
                       check=True, stdout=log, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    launch(int(sys.argv[1]))
