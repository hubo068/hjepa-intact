"""One early displacement per frozen policy. No retries, fitting, or blind access."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import hl_record_trial as movie
import net_record_trial as net
import net_verify as audit
from hl_trial import BASE, ROOT, export, local_dependencies, output, read, runner, save, sealed, sha
from shift_record import EVENT, JOBS, KEY, SCHEDULE

REVIEW = "06100c62c2db8c9be5d074448363bb0c20b8728ee73c182415d9eb6753b90a76"
SECONDS = 330
STAGES = ("unit","pilot","fit","c","r12","verify")


def design():
    # The parent CPU repair sealed the intact network take including its failed audit.
    sealed(audit.KEY,REVIEW)
    prior = read(audit.SOURCE/"plan.json")
    assert sha(audit.SOURCE/"plan.json") == audit.PARENT
    assert prior["plan"]["campaign"]["history"]["left"] == net.LEFT_SHA
    cfg = prior["plan"]["campaign"]
    take = read(output(net.KEY,"evaluate")/"result.json")
    assert take["plan"] == audit.PARENT
    elapsed = cfg["previous_gpu_seconds"]+take["result"]["gpu_seconds"]
    episodes = cfg["previous_episodes"]+take["result"]["episodes"]
    assert episodes == 72 and episodes+2 <= 80 and elapsed+2*SECONDS <= 3600
    files = set(prior["files"])
    files.update(("src/shift_record.py","src/shift_trial.py","src/test_shift_record.py",
                  "src/shift_record.sh","src/net_verify.py","src/test_net_verify.py"))
    files.update(local_dependencies(files))
    for d in (audit.SOURCE,audit.REPAIR):
        files.update(str((d/n).relative_to(ROOT)) for n in audit.PROOFS)
    files.update(str((output(net.KEY,"evaluate")/n).relative_to(ROOT))
                 for n in ("state.npz","config.json","result.json"))
    files.add(str((output(audit.KEY,"verify")/"result.json").relative_to(ROOT)))
    tasks = []
    for stage in STAGES:
        cost = dict(cpu=1)
        names = ["result.json"]
        if stage == "fit":
            names.extend(["schedule.json","c.json","r12.json"])
        if stage in JOBS:
            cost = dict(gpu_seconds=SECONDS,episodes=1)
            names.extend(["state.npz","config.json","tx62.npz","trace.jsonl","hl_sim.log",
                          "hl_complete.json","shift.json"])
            names.extend(net.frame_name(i) for i in range(1,net.STEPS+1))
            if stage == "r12":
                names.extend(["network.npz","vision100.json"])
                names.extend(net.wrist_name(q,i) for q in range(4,118) for i in (1,2))
        tasks.append(dict(id=stage,script="src/shift_trial.py",args=[stage],outputs=names,
                          needs=[t["id"] for t in tasks],cost=cost,attempts=1))
    return dict(run_id=KEY,inputs=sorted(files),tasks=tasks,budget=dict(cpu=4,gpu_seconds=2*SECONDS,episodes=2),
        campaign=dict(objective="Early red-block displacement during the first reach in both recordings",
            hypothesis="A shifted grasp needs enough online correction to lift the block in the first reach",
            history=dict(C=net.LEFT_SHA,R12=audit.PARENT,repair=REVIEW),schedule=SCHEDULE,
            previous_gpu_seconds=elapsed,previous_episodes=episodes,gpu=3,training=[],blind_access=False,
            family=[],pilot="CPU-only tests and frozen single-slot forward pass",
            criterion="15 continuous held steps in first red pickup phase (21-135). Also report full transfer, placement and event.",
            diagnostics="Check physical jump and TCP change versus the original at closure, RGB and initial states.",
            limitations="One known layout, early timing before C rechecks, not a statistical comparison.",
            stop="One take per policy. Preserve failures, no tuning, no extra attempts.",
            next="Independently audit and compare every frame using post-step indices."))


def score(folder,stage):
    import numpy as np
    import hl_score as h
    with audit.runtime_projection():
        result = (movie.verify if stage == "c" else net.verify)(folder)
    if stage == "r12":
        assert max(result["replay_max_abs"].values()) < 1.e-6
    intervention = read(folder/"shift.json")
    assert all(intervention[k]==v for k,v in EVENT.items())
    np.testing.assert_allclose(np.subtract(intervention["requested"],intervention["before"]),
                               EVENT["delta_m"]+[0.]*4,atol=1.e-7,rtol=0.)
    index = read(folder/"config.json")["objects"].index(EVENT["name"])
    with np.load(folder/"state.npz") as z:
        arm = z["arm"][:,0]
        obj = z["objects"][:,0]
        block = obj[:,index]
        if stage == "r12":
            result["projection"] = audit.compare(z["request"][:,0],z["commands"][:,0])
    i = EVENT["step"]-1
    jump = (block[i,:3]-block[i-1,:3])*1000
    np.testing.assert_allclose(jump,[0.,30.,0.],atol=.2,rtol=0.)
    tcp = h._tcp(arm[:,7:])
    center = h._center(block)
    gap = np.linalg.norm(tcp-center,axis=1)
    held = ((center[:,2]-center[19,2]>=.020) & (gap<.040) & (arm[:,13]<3.2))
    first = np.flatnonzero(np.convolve(held[20:135],np.ones(15,int),"valid")==15)
    control = output(net.LEFT if stage == "c" else net.KEY,"evaluate")
    with np.load(control/"state.npz") as original:
        hand = h._tcp(original["arm"][:,0,7:])
        same = obj[19,:,:3]-original["objects"][19,0,:,:3]
    result["disturbance"] = dict(jump_mm=jump.tolist(),first_red_pick=int(first[0])+21 if len(first) else None,
        original_layout_gap_mm=float(np.linalg.norm(same,axis=1).max()*1000),
        reach_before_mm=float(np.linalg.norm(tcp[24]-tcp[19])*1000),
        tcp_change_at_80_mm=((tcp[79]-hand[79])*1000).tolist())
    return result


def task(stage,out):
    if stage == "unit":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        net.task(stage,out)
        subprocess.run([sys.executable,"-B","-m","unittest","test_net_verify","test_shift_record"],check=True)
        subprocess.run(["bash","-n","src/shift_record.sh"],check=True)
        return dict(ok=True)
    if stage == "pilot":
        return net.task(stage,out)
    if stage == "fit":
        save(out/"schedule.json",SCHEDULE)
        for label,job in JOBS.items():
            save(out/(label+".json"),job)
        return dict(training=False,updates=0,weights={k:sha(ROOT/k) for k in net.MODEL})
    paths = {k:Path(v) for k,v in json.loads(os.environ["HJ_NEEDS"]).items()}
    assert read(paths["fit"]/"schedule.json") == SCHEDULE
    if stage in JOBS:
        schedule = paths["fit"]/(stage+".json")
        assert read(schedule) == JOBS[stage]
        begin = time.monotonic()
        subprocess.run(["timeout","-k","5",str(SECONDS-6),"bash","src/shift_record.sh","3",
                        str(out),str(schedule)],check=True)
        elapsed = time.monotonic()-begin
        assert elapsed <= SECONDS
        assert read(out/"hl_complete.json") == dict(job=JOBS[stage],frames=net.STEPS,gpu=3)
        return dict(episodes=1,gpu_seconds=elapsed,frames=net.STEPS)
    assert stage == "verify"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return {j["variant"]:score(paths[k],k) for k,j in JOBS.items()}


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
