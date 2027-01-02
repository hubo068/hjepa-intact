"""Rerecord both versions of C in the sealed step-50 scenario."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import hl_record_trial as movie
import shift_audit
import shift_trial
from hl_trial import BASE, ROOT, export, output, read, runner, save, sealed, sha
from shift50_record import KEY as EARLY, EVENT
from follow_record import KEY

ORIGINAL = "07878c83e50d01cf47673af2d6d1d74f00b73238dfa3d4440b6441950ff2b504"
STAGES = ("unit","pilot","fit","baseline","follow","verify")
SCHEDULE = dict(event=EVENT,policy="TrackingRule",baseline=ORIGINAL,job=movie.JOB)
SECONDS = 300


def design():
    parent,state = sealed(EARLY,ORIGINAL)
    cfg = parent["campaign"]
    assert cfg["schedule"]["C"] == movie.JOB
    assert all(cfg["schedule"][k]==v for k,v in EVENT.items())
    old = output(EARLY,"c")
    assert state["accepted"]["c"]["hashes"]["state.npz"] == sha(old/"state.npz")
    assert sha(ROOT/"src/hl_c.py") == "0389f275a0171df70d6856e1592bb580f68e9fb0c2637765d5331189ba705c13"
    current = (ROOT/"src/follow_policy.py").read_bytes()
    assert current.partition(b"\n\nclass TrackingRule(")[0] == (ROOT/"src/hl_c.py").read_bytes()
    files = set(parent["inputs"])
    files.update("src/"+n for n in ("follow_record.sh","follow_record.py","follow_trial.py",
                                    "test_follow_policy.py","follow_policy.py"))
    files.update(str((BASE/EARLY/n).relative_to(ROOT)) for n in ("plan.json","events.json","state.json"))
    files.update(str((old/n).relative_to(ROOT)) for n in state["accepted"]["c"]["hashes"] if n!="hl_sim.log")
    files.update(str(n.relative_to(ROOT)) for n in (old.parent/"receipt.json",output(EARLY,"r12")/"result.json",
                                                     output(EARLY,"verify")/"result.json"))
    spent = cfg["previous_gpu_seconds"] + sum(read(output(EARLY,k)/"result.json")["result"]["gpu_seconds"]
                                             for k in ("c","r12"))
    assert spent <= 3600 and cfg["previous_episodes"]+2 == 76
    tasks = []
    for stage in STAGES:
        cost,names = {"cpu":1},["result.json"]
        if stage == "fit":
            names += ["schedule.json","job.json"]
        if stage in ("baseline","follow"):
            cost = dict(gpu_seconds=SECONDS,episodes=1)
            names = next(t["outputs"] for t in parent["tasks"] if t["id"]=="c")
        tasks.append(dict(id=stage,script="src/follow_trial.py",args=[stage],cost=cost,
                          outputs=names,needs=[t["id"] for t in tasks],attempts=1))
    return dict(run_id=KEY,inputs=sorted(files),tasks=tasks,budget=dict(cpu=4,gpu_seconds=2*SECONDS,episodes=2),
        campaign=dict(objective="After a late shift, compare five-step tracking and alignment to frozen C.",
            hypothesis="Reacquiring the red target before descending can restore the pickup and placement.",
            criterion="Red transfer and stable placement by step 590. Retain the first 21-135 step pickup metric, "
                      "exact displacement tolerance (0.2 mm), closure alignment and three-block event separately.",
            pilot="Replay initial history on CPU and test observation loss, displacement and alignment.",
            previous_gpu_seconds=spent,previous_episodes=76,schedule=SCHEDULE,gpu=3,
            blind_access=False,training=[],family=[],retries=0,
            limitations="One familiar layout, bundled changes to perception timing and motion, descriptive only.",
            stop="Two fresh takes, one per controller. Retain failures. No training or additional shots.",
            next="Compare both recordings by simulation step and audit the delivered frames."))


def pilot():
    import cv2
    from follow_policy import TrackingRule
    folder = output(EARLY,"c")
    r = TrackingRule(np.asarray(read(folder/"config.json")["home"][0]))
    r.history.append(None)
    cv2.setNumThreads(1)
    with np.load(folder/"state.npz") as z:
        for q in range(1,11):
            t = 5*q
            front = cv2.imread(str(folder/movie.frame_name(t)))[:,:,::-1]
            cmd,row = r.step(q,front,z["arm"][t-1,0],z["commands"][t-1,0].astype(np.float32))
            assert np.isfinite(cmd).all()
            if q>=4:
                assert row["tracking"]["step"]==t and not row["tracking"]["close"]
                assert np.all(cmd[:,13] == 4.5)
    return dict(observed_through=t,last=row["tracking"])


def score(d):
    import hl_score as h
    with shift_trial.audit.runtime_projection():
        report = movie.verify(d)
    index = read(d/"config.json")["objects"].index("red_brick")
    with np.load(d/"state.npz") as a:
        arm,block = a["arm"][:,0],a["objects"][:,0,index]
        start = (arm[19],a["objects"][19,0])
    with patch.object(shift_trial,"EVENT",EVENT):
        diag = shift_audit.movement(read(d/"shift.json"),block)
    center = h._center(block)
    held = ((center[:,2]-center[19,2]>=.020) & (np.linalg.norm(h._tcp(arm[:,7:])-center,axis=1)<.040)
            & (arm[:,13]<3.2))
    first = np.flatnonzero(np.convolve(held[20:135],np.ones(15,int),"valid")==15)
    diag["first_red_pick"] = int(first[0])+21 if len(first) else None
    report["disturbance"] = diag
    return report,start


def task(stage,out):
    if stage not in ("baseline","follow"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if stage == "unit":
        movie.task("unit",out)
        subprocess.run([sys.executable,"-B","-m","unittest","test_follow_policy","test_shift50_record",
                        "test_shift_audit"],check=True)
        subprocess.run(["bash","-n","src/follow_record.sh"],check=True)
        return dict(ok=True)
    if stage == "pilot":
        return pilot()
    if stage == "fit":
        save(out/"schedule.json",SCHEDULE)
        save(out/"job.json",movie.JOB)
        return dict(training=False,updates=0,policy=sha(ROOT/"src/follow_policy.py"))
    paths = {k:Path(v) for k,v in json.loads(os.environ["HJ_NEEDS"]).items()}
    assert read(paths["fit"]/"schedule.json")==SCHEDULE and read(paths["fit"]/"job.json")==movie.JOB
    if stage in ("baseline","follow"):
        start = time.monotonic()
        subprocess.run(["timeout","-k","5",str(SECONDS-6),"bash","src/follow_record.sh","3",
                        str(out),str(paths["fit"]/"job.json")],check=True)
        elapsed = time.monotonic()-start
        assert elapsed <= SECONDS and read(out/"hl_complete.json")==dict(job=movie.JOB,frames=590,gpu=3)
        return dict(episodes=1,gpu_seconds=elapsed,frames=590)
    assert stage == "verify"
    baseline,a = score(paths["baseline"])
    follow,b = score(paths["follow"])
    for left,right in zip(a,b):
        np.testing.assert_array_equal(left,right)
    np.testing.assert_allclose(baseline["disturbance"]["jump_mm"],follow["disturbance"]["jump_mm"],
                               atol=.2,rtol=0.)
    return dict(baseline=baseline,follow=follow)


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
