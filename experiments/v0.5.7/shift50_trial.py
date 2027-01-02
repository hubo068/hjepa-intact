"""Two new takes on the original layout, after the only red-target recheck."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from hl_trial import BASE, ROOT, export, output, read, runner, save, sealed, sha
import shift_audit as prior
import shift_trial as original
from shift50_record import EVENT, JOBS, KEY, SCHEDULE

REVIEW = "6e31e088872825c84cd7c5eab0a58abb63871263fb6c9661773cead168e78dfe"
SECONDS = {"c":176, "r12":181}
STAGES = original.STAGES


def design():
    sealed(prior.KEY, REVIEW)
    frozen = read(prior.SOURCE/"plan.json")
    assert sha(prior.SOURCE/"plan.json") == prior.PARENT
    plan = frozen["plan"]
    cfg = plan["campaign"]
    assert cfg["schedule"] == original.SCHEDULE and dict(cfg["schedule"], step=50) == SCHEDULE
    assert tuple(t["id"] for t in plan["tasks"]) == STAGES
    elapsed, count = cfg["previous_gpu_seconds"], cfg["previous_episodes"]
    files = set(frozen["files"])
    for d in (prior.SOURCE,prior.REPAIR):
        files.update(str((d/k).relative_to(ROOT)) for k in prior.PROOFS)
    for label in JOBS:
        d = output(original.KEY,label)
        item = read(d/"result.json")
        assert item["plan"] == prior.PARENT and item["result"]["episodes"] == 1
        elapsed += item["result"]["gpu_seconds"]
        count += 1
        files.update(str(f.relative_to(ROOT)) for f in (d/"result.json",d.parent/"receipt.json"))
    assert count == 74 and count+2 <= 80 and elapsed+sum(SECONDS.values()) <= 3600
    files.add(str((output(prior.KEY,"verify")/"result.json").relative_to(ROOT)))
    files.update("src/"+s for s in ("shift_audit.py","shift50_record.py","shift50_trial.py",
                 "shift50_record.sh","test_shift50_record.py","test_shift_audit.py"))
    plan.update(run_id=KEY, inputs=sorted(files))
    plan["budget"]["gpu_seconds"] = sum(SECONDS.values())
    for job in plan["tasks"]:
        assert job["attempts"] == 1
        job["script"] = "src/shift50_trial.py"
        if job["id"] in JOBS:
            job["cost"]["gpu_seconds"] = SECONDS[job["id"]]
    cfg.update(objective="Shift the red brick 30 mm along +Y immediately before step 50, after C rechecks",
               hypothesis="After the fixed recheck, the policies may continue towards the original red target",
               schedule=SCHEDULE, previous_gpu_seconds=elapsed, previous_episodes=count,
               early_plan=prior.PARENT, early_audit=REVIEW,
               diagnostics="Audit the requested 30 mm and report the original +/-0.2 mm post-step verdict separately. "
                           "If it fails retain the observation only. Check matched shifts and step-35 recheck.",
               limitations="One known layout, one pair. Preserve failure. This tests correction before closure.",
               next="Compare to the unperturbed recordings and the earlier displacement at step 26.")
    return plan


def score(label):
    import hl_score as h
    # Reuse identical scoring with the new input path and step. Both errors and
    # successes are data, including a failed post-physics 0.2 mm tolerance test.
    with patch.object(original,"KEY",KEY), patch.object(original,"EVENT",EVENT):
        result = prior.assess(label)
    d = output(KEY,label)
    with np.load(d/"state.npz") as state:
        tip = h._tcp(state["arm"][:,0,7:])
    diag = result["disturbance"]
    diag["reach_before_mm"] = float(np.linalg.norm(tip[EVENT["step"]-2]-tip[19])*1000)
    if label == "c":
        meta = json.loads((d/"trace.jsonl").read_text().splitlines()[7])["meta"]
        diag["red_recheck_at_35"] = meta["recheck"]
        assert meta["recheck"]["color"] == 0
    return result


def task(stage,out):
    if stage == "unit":
        original.task(stage,out)
        subprocess.run([sys.executable,"-B","-m","unittest","test_shift_audit","test_shift50_record"],check=True)
        subprocess.run(["bash","-n","src/shift50_record.sh"],check=True)
        return dict(ok=True)
    if stage in ("pilot","fit"):
        with patch.object(original,"SCHEDULE",SCHEDULE):
            return original.task(stage,out)
    paths = {k:Path(v) for k,v in json.loads(os.environ["HJ_NEEDS"]).items()}
    assert read(paths["fit"]/"schedule.json") == SCHEDULE
    if stage in JOBS:
        schedule = paths["fit"]/(stage+".json")
        assert read(schedule) == JOBS[stage]
        limit = SECONDS[stage]
        start = time.monotonic()
        subprocess.run(["timeout","-k","2",str(limit-3),"bash","src/shift50_record.sh","3",
                        str(out),str(schedule)],check=True)
        elapsed = time.monotonic()-start
        assert elapsed <= limit
        assert read(out/"hl_complete.json") == dict(job=JOBS[stage],frames=590,gpu=3)
        return dict(episodes=1,gpu_seconds=elapsed,frames=590)
    assert stage == "verify"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    scores = {j["variant"]:score(k) for k,j in JOBS.items()}
    a,b = [scores[k]["disturbance"] for k in ("C","R12")]
    np.testing.assert_allclose(a["jump_mm"], b["jump_mm"], atol=.2, rtol=0.)
    return scores


def main():
    assert __debug__ and Path.cwd() == ROOT and (ROOT/"data").resolve() == Path("/data/hubo/maniparena")
    action = sys.argv[1]
    d = BASE/KEY
    if action in ("freeze","run","export"):
        assert sys.argv[2] == KEY
        if action == "freeze":
            plan = design()
            print(json.dumps(dict(plan_sha256=runner.freeze(plan,d),budget=plan["budget"])))
        elif action == "run":
            assert runner.run(d,sys.argv[3])["status"] == "done"
        else:
            export(KEY,sys.argv[3])
        return
    assert os.environ["HJ_RUN_ID"] == KEY and action == os.environ["HJ_TASK_ID"] and action in STAGES
    stamp = os.environ["HJ_PLAN_SHA256"]
    out = Path(os.environ["HJ_TASK_DIR"])
    assert out == output(KEY,action) and sha(d/"plan.json") == stamp
    save(out/"result.json",dict(result=task(action,out),stage=action,plan=stamp))


if __name__ == "__main__":
    main()
