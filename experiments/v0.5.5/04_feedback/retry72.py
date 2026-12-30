"""Workflow adapter for supervised correction collection. No policy evaluation."""
import subprocess
import sys

import collect73 as collection
from protocol72 import node, contract, run_many, digest, load


def design():
    spec=collection.protocol()
    deps=["src/"+key for key in (*collection.SOURCES,"test_teacher73.py")]
    deps+=["cache/v055c/dino65.pt"]
    for j in spec["jobs"]:
        deps.extend("runs/"+j["anchor"]+"/"+k for k in ("fork.npz","state.npz","config.json","tx62.npz"))
    return contract("v055i_retry",
        "Collect verified single-piece visual expert corrections from deliberately perturbed starts",
        deps, [node("unit",[]),node("collect",["unit"],episodes=80),node("verify",["collect"])],
        controls="one unperturbed slot per batch and nine commanded perturbations",
        partition="original 70 train, 10 development, no screen",
        acceptance=spec["teach"], jobs=spec["jobs"], dino=spec["dino"],
        scope="single assigned block. Separate attempted command, measured failure and physical recovery.")


def execute(stage,plan):
    if stage=="unit":
        subprocess.run([sys.executable,"-B","-m","unittest","test_teacher73"],check=True)
        subprocess.run([sys.executable,"-B","src/collect73.py","lock"],check=True)
        assert load(collection.LOCK)["jobs"]==plan["campaign"]["jobs"]
        return dict(lock=digest(collection.LOCK))
    if stage=="collect":
        run_many([["bash","src/launch73.sh",str(i),"a"] for i in range(4)])
        paths=[collection.CACHE/("retry_"+j["tag"]+".json") for j in plan["campaign"]["jobs"]]
        return dict(batches={p.name:digest(p) for p in paths})
    if stage!="verify":
        raise ValueError(stage)
    collection.check()
    file=collection.REPORT/"summary.json"
    answer=load(file)
    return dict(sha=digest(file),train=answer["train"],dev=answer["dev"])
