"""A separately budgeted, single-take demonstration. No additional test comparison."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from hl_record import JOB, SEED, STEPS, frame_name
from hl_trial import BASE, IDS, ROOT, STAGES, export, local_dependencies, output, read, runner, save, sha

KEY = "v057_hl_movie"
PAIR = "b20017701a9970a0d9e65c5748ab38ab28890344eb3975d788cd47322aced4a0"
SECONDS = 900
POLICY = ("hl_policy.py","hl_b.py","hl_c.py","moves43.py","sort04.py","scene_isaac04.py",
          "pick51.py","hl_score.py","score65.py","bench58.py","bench57.py")


def previous():
    old = BASE/IDS[-1]/"plan.json"
    assert sha(old) == PAIR
    plan = read(old)
    assert any(j.get("variant") == "C" and SEED in j["seeds"] for j in plan["plan"]["campaign"]["jobs"])
    for name in POLICY:
        assert sha(ROOT/"src"/name) == plan["files"]["src/"+name], name
    budgets = dict(plan["plan"]["campaign"]["previous"], **{IDS[-1]:PAIR})
    elapsed, episodes = 0., 0
    inputs = []
    for k in IDS:
        d = BASE/k
        state = read(d/"state.json")
        assert state["status"] == "done" and sha(d/"plan.json") == budgets[k] == state["plan_sha256"]
        result = output(k,"evaluate")/"result.json"
        assert sha(result) == state["accepted"]["evaluate"]["hashes"]["result.json"]
        item = read(result)
        assert item["plan"] == budgets[k]
        elapsed += item["result"]["gpu_seconds"]
        episodes += item["result"]["episodes"]
        inputs.extend(str(p.relative_to(ROOT)) for p in (d/"plan.json",d/"state.json",result))
    assert episodes == 70 and elapsed+SECONDS <= 3600
    return elapsed, inputs


def design():
    elapsed, prior = previous()
    files = {"src/"+s for s in (*POLICY,"hl_record.py","hl_record.sh","hl_record_trial.py",
             "test_hl_record.py","test_hl_revisions.py","test_hl_policy.py","test_hl_score.py",
             "env.sh","isolate65.py","baseline62.py","replay58.py")}
    files.update(local_dependencies(files))
    files.update(prior)
    files.update("runtime/isaac04/sim/src/maniparena_sim/"+path for path in
                 ("policy/robot_policy.py","task/sort_blocks.py","environment/builder.py"))
    tasks = []
    for stage in STAGES:
        outputs = ["result.json"]
        cost = dict(cpu=1)
        if stage == "fit":
            outputs.append("schedule.json")
        if stage == "evaluate":
            cost = dict(gpu_seconds=SECONDS, episodes=1)
            outputs.extend(["config.json","state.npz","tx62.npz","trace.jsonl","hl_sim.log","hl_complete.json"])
            outputs.extend(frame_name(i) for i in range(1,STEPS+1))
        tasks.append(dict(id=stage,script="src/hl_record_trial.py",args=[stage],outputs=outputs,
                          needs=[t["id"] for t in tasks],cost=cost,attempts=1))
    return dict(run_id=KEY, inputs=sorted(files), tasks=tasks,
                budget=dict(cpu=4,gpu_seconds=SECONDS,episodes=1),
                campaign=dict(objective="Record every post-step camera sample using frozen C",
                              hypothesis="One frame per 30 Hz control step can be archived and aligned",
                              criterion="590 ordered front frames and independent score agreement",
                              history=PAIR, job=JOB, previous_gpu_seconds=elapsed, previous_episodes=70,
                              gpu=3, blind_access=False, training=[], family=[], retries=0,
                              stop="One take, no replacements or additional tuning. Keep all failures.",
                              next="Offline encode and decode check only. Exclude from comparison."))


def verify(data):
    import numpy as np
    import cv2
    import hl_score as h
    from score65 import score
    # The frozen panel reader uses a module constant for the batch dimension.
    with patch.object(h,"N",1):
        cfg, a, err = h._panel(data,[SEED],STEPS)
        targets, _, _ = h._trace(data,a,cfg["start"])
    assert cfg["job"] == JOB
    arm, objects = a["arm"][:,0], a["objects"][:,0]
    home = np.asarray(cfg["home"][0])
    phys = h._physical(arm,objects,cfg["objects"],home)
    old = score(arm,objects,a["success"][:,0],cfg["objects"],home,targets[0])
    h._check(phys,old)
    for t in range(1,STEPS+1):
        image = cv2.imread(str(data/frame_name(t)))
        assert image is not None and image.shape == (720,1280,3)
    coverage = h._coverage(a["request"][20:,0],a["command_sent"][20:,0],arm[20:])
    return dict(seed=SEED,variant="C",frames=STEPS,physical=phys,native=old["native"],
                targets=targets[0],native_error=err[0].tolist(),coverage=coverage)


def task(stage,out):
    if stage == "unit":
        subprocess.run([sys.executable,"-B","-m","unittest","test_hl_policy","test_hl_score",
                        "test_hl_revisions","test_hl_record"],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        subprocess.run(["bash","-n","src/hl_record.sh"],check=True)
        return dict(ok=True)
    if stage == "pilot":
        elapsed,_ = previous()
        assert (ROOT/"runtime/isaac04/labenv/bin/python").is_file()
        return dict(prior=elapsed,slots=1,policy="C",gpu=3)
    if stage == "fit":
        save(out/"schedule.json",JOB)
        return dict(training=False,updates=0,policy={k:sha(ROOT/"src"/k) for k in POLICY})
    paths = {k:Path(v) for k,v in json.loads(os.environ["HJ_NEEDS"]).items()}
    schedule = paths["fit"]/"schedule.json"
    assert read(schedule) == JOB
    if stage == "evaluate":
        begin = time.monotonic()
        subprocess.run(["timeout","-k","5",str(SECONDS-6),"bash","src/hl_record.sh","3",
                        str(out),str(schedule)],check=True)
        elapsed = time.monotonic()-begin
        assert elapsed <= SECONDS and read(out/"hl_complete.json") == dict(job=JOB,frames=STEPS,gpu=3)
        return dict(episodes=1,gpu_seconds=elapsed,frames=STEPS)
    assert stage == "verify"
    return verify(paths["evaluate"])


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
