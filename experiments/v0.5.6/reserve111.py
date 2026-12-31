"""Keep GPU 3 free after the user's request. No change to trials or evaluation."""
import os
import sys
from unittest.mock import patch

from protocol107 import IDS, PAIR, ROOTS, ROOT, LIMITS, load, p, run_many

WIDTH = {ROOTS: 2, PAIR: 3}
COUNT = {ROOTS: 2, PAIR: 16}


def current():
    name = os.environ["HJ_RUN_ID"] if "HJ_TASK_ID" in os.environ else sys.argv[2]
    assert name in WIDTH
    return name


def delegate(name):
    import trial108, roots108
    return roots108 if name == ROOTS else trial108


def design():
    name = current()
    # Retain the original module in the dependency manifest and reproduce its full design.
    with patch.dict(p.STUDIES, IDS):
        plan = delegate(name).design()
    campaign = plan["campaign"]
    n = WIDTH[name]
    entries = campaign["panels" if name == ROOTS else "jobs"]
    assert len(entries) == COUNT[name] and len({j["run"] for j in entries}) == len(entries)
    ceiling = LIMITS[name][1]
    assert n*ceiling <= plan["budget"]["gpu_seconds"]
    campaign["device_schedule"] = dict(visible=list(range(n)), withheld=[3],
        wall_limit=ceiling, max_device_seconds=n*ceiling,
        indices=[list(range(i, len(entries), n)) for i in range(n)])
    plan["inputs"] = sorted(set(plan["inputs"]) | {
        "src/reserve111.py","src/launch111.sh","src/probe111.py","src/test_reserve111.py"})
    for t in plan["tasks"]:
        t["script"] = "src/reserve111.py"
    return plan


def reduced(commands):
    name = current()
    n = WIDTH[name]
    old, seconds = LIMITS[name]
    path = "src/launch72.sh" if name == ROOTS else "src/launch108.sh"
    assert commands == [["bash", path, str(i), name] for i in range(old)]
    jobs = load(ROOT/"runs"/name/"schedule.json")
    assert len(jobs) == COUNT[name]
    run_many([["timeout","-k","5",str(seconds-5),"bash","src/launch111.sh",str(i),name]
              for i in range(n)])


def execute(stage, plan):
    name = current()
    if stage == "unit":
        run_many([[sys.executable,"-B","-m","unittest","test_reserve111"]],False)
    with patch.object(delegate(name),"bounded",reduced):
        return delegate(name).execute(stage,plan)


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update({name:"reserve111" for name in WIDTH})
    p.main(sys.argv[1:])
