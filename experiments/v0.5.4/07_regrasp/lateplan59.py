"""Additional historical late-release screening. Separate immutable lanes and outputs."""
import json
import os
import subprocess
import sys
import time

from study59 import L, D, digest, save
from settle59 import MODES


def launch(g):
    assert g in (0, 1)
    tag = f"v054c_late{g}"
    post = json.loads((L / "v054c_post.json").read_text())["study"][0]["job"]
    assert post["origin"] == 400 and post["branches"] == ["free"]
    assert digest(D / post["reference"] / "state.npz") == post["sha"]
    order = MODES[::-1] if g else MODES
    save(L / (tag + "_start.json"), dict(time=time.ctime(), gpu=g, num=10,
         task="sort_blocks", order=order, source=digest("src/settle59.py")))
    for k, mode in enumerate(order):
        save(L / f"{tag}_{k:02d}.json", dict(post, placement=mode))
    save(L / f"{tag}_{len(order):02d}.json", dict(mode="stop"))
    with (L / (tag + ".launcher")).open("x") as log:
        subprocess.run(["bash", "src/launch59.sh"], env=dict(os.environ, GPU43=str(g), RUN=tag),
                       check=True, stdout=log, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    launch(int(sys.argv[1]))
