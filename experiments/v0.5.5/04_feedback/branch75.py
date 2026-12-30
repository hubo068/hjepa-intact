"""Bounded CPU-only branch for the V0.5.5 third supplement daily entry."""
import os
from pathlib import Path
import subprocess
import sys

from protocol72 import contract, node
from science_checks import digest, load, require
import transfer75 as experiment

RUN = "v055i_transfer"
OUT = Path("runs")/RUN
INPUTS = list(experiment.FIXED) + [
    "src/"+name+".py" for name in
    ("intact","actor62","windows62","triplet62","metrics62","transfer75","test_transfer75","isaac_evidence")]


def design():
    return contract(RUN, "Block-only MT1 transfer to real fruit/button demonstration clips",
                    INPUTS, [node("unit",[]),node("fit",["unit"],cpu=1,updates=6480),
                             node("verify",["fit"])],
                    hypothesis="Compared to target-only fitting, prior learning reduces 5x2 XYZ error",
                    criterion="paired track error differences, two-sided Holm across 8 contrasts, alpha=.05",
                    steps=experiment.STEPS, batch=experiment.BATCH, groups=list(experiment.GROUPS),
                    seeds=list(experiment.SEEDS), targets=list(experiment.TARGETS), samples=list(experiment.SIZES),
                    tasks=len(experiment.JOBS), source=experiment.SOURCE.as_posix(),
                    old_task="block error after minus before adaptation", cpu_threads=4,
                    limitations="historical three-task training scale, offline teacher-forced, no strict zero-shot")


def execute(stage,plan):
    require(plan == design(),"transfer campaign drift")
    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
             OPENBLAS_NUM_THREADS="4")
    def run(*args):
        subprocess.run([sys.executable,"-B",*args], check=True,env=env)
    if stage=="unit":
        require(not OUT.exists() and len(experiment.JOBS)*experiment.STEPS==6480, "run collision or budget")
        experiment.design()
        run("-m","unittest","test_transfer75")
        return {"unit":"PASS","version":digest(Path("src/transfer75.py"))}
    require(stage in ("fit","verify"), "unknown transfer phase")
    cmd=["src/transfer75.py","--out",str(OUT)]
    summary=OUT/"summary75.json"
    if stage=="verify":
        import json
        fit=Path(json.loads(os.environ["HJ_NEEDS"])["fit"])
        require(load(fit/"result.json")["result"]["sha256"]==digest(summary),"different summary")
        cmd.append("--verify")
    run(*cmd)
    report=load(summary)
    require(len(report["tests"])==8 and len(report["details"])==36 and
            report["plan"]==experiment.design(), "transfer coverage")
    return dict(summary=summary.as_posix(),sha256=digest(summary),jobs=len(report["details"]),
                comparisons=len(report["tests"]),weight_replay=stage=="verify")
