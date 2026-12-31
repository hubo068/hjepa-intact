"""One preregistered non-neural campaign. No weights, demos or gradient placeholders."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import science_runner as runner
from science_checks import accept
from screen72 import local_dependencies

ROOT = Path("/data/hubo/H-JEPA+INTACT")
BASE = ROOT/"runs/research"
STUDY = "v057_hl"
IDS = tuple(STUDY+"_"+k for k in ("a", "b", "c", "pair"))
WALL = (610, 555, 555, 1880)
GPU = 3
STAGES = ("unit", "pilot", "fit", "evaluate", "verify")
ROOTS = random.Random(570031).sample(range(181000000, 184000000), 30)
DEV, TEST = ROOTS[:10], ROOTS[10:]
PROTOCOL = dict(study=STUDY, objective="Controlled RGB geometric sorting with no network",
    history="V056_switch uses 590 steps and physical event. V054 has geometry baselines.",
    hypothesis="Revisions from ten development layouts improve full three-colour event rate on fresh layouts.",
    criterion="A vs locked revision, positive paired gain with two-sided exact sign p<.05. All failures count.",
    domain="ManipArena sort_blocks Isaac, extended success flag, no physical robot or recorded trajectories",
    blind_access=False, training=[], observations=["front RGB", "measured pose and jaws", "last sent", "clock"],
    seeds=ROOTS, draw=570031, dev=DEV, heldout=TEST, groups=["A","B","C"],
    select="Best B/C by dev events, then stable placed pieces, then earlier revision. A always retained.",
    family=["revision minus A, paired event"], primary="score65.event", alpha=.05,
    interval="paired percentile bootstrap, 20000 draws, seed 570032",
    pilot="A opens development. Require complete prefix, packet, replay and score evidence, no success floor.",
    budget=dict(gpu=GPU, max_gpus=1, gpu_seconds=3600, episode_cap=80, episodes=70,
                prefixes=30, phases=dict(zip(IDS,WALL)), retries=0),
    stop="No replacements, extra trials or automatic recovery. No test results before selection.",
    next="Audit failures and transfer limitations separately. Do not claim superiority to learned networks.")
read, save, sha = runner.read, runner.save, runner.digest


def output(key, stage):
    return BASE/key/"attempts"/stage/"1/out"


def outputs(jobs):
    files = ["hl_sim.log", "hl_complete.json"]
    for j in jobs:
        cap = j["mode"] == "capture"
        items = ["state.npz", "tx62.npz", "config.json", "trace.jsonl", "elapsed.json", "result.json"]
        items += ["fork.npz"] if cap else ["restored.npz", "restore.json"]
        ticks = range(5) if cap else [*range(10,118,10),118]
        items.extend(f"{i}_{q:03}_{v}.jpg" for q in ticks for i in range(10)
                     for v in (range(3) if cap else (0,)))
        files.extend(j["name"]+"/"+item for item in items)
    return files


def schedule(idx):
    if idx < 3:
        ref = "dev_cap"
        jobs = [dict(name=ref, seeds=DEV, mode="capture")] if not idx else []
        one = dict(name="dev_"+str(idx), seeds=DEV, mode="sort", anchor=ref, variant="ABC"[idx])
        if idx:
            one.update(anchor_path=str(output(IDS[0],"evaluate")/ref))
        return jobs+[one]
    def quality(k):
        rows = read(output(IDS[k],"verify")/"result.json")["result"]["rows"]
        assert [r["seed"] for r in rows] == DEV
        return (sum(r["event"] for r in rows), sum(r["count"] for r in rows), -k)
    chosen = "ABC"[max((1,2), key=quality)]
    jobs = []
    for i, order in enumerate((("A",chosen),(chosen,"A"))):
        roots = TEST[i*10:(i+1)*10]
        ref = f"panel{i}_cap"
        jobs.append(dict(name=ref, seeds=roots, mode="capture"))
        jobs.extend(dict(name=f"panel{i}_{v}", seeds=roots, mode="sort", anchor=ref, variant=v)
                    for v in order)
    return jobs


def sealed(key, approval):
    d = BASE/key
    with runner.lock(d/"run.lock"), runner.lock(d/"worker.lock"):
        p,s = runner.load(d, approval)
        assert s["status"] == "done" and runner.unchanged(d,p,s,approval,accept)
        return p,s


def design(idx):
    assert sum(WALL) == 3600 and len(set(ROOTS)) == 30
    files = {"src/"+s for s in ("hl_sim.py","hl_launch.sh","hl_policy.py","hl_trial.py",
             "test_hl_policy.py","test_hl_score.py","hl_score.py","env.sh","controller58.py",
             "score65.py","bench58.py","science_entry.py","science_remote.py")}
    files.update("src/hl_"+v+".py" for v in "bc"[:idx])
    files.update(local_dependencies(files))
    previous = {}
    for key in IDS[:idx]:
        d = BASE/key
        digest = sha(d/"plan.json")
        plan, state = sealed(key, digest)
        assert plan["campaign"]["protocol"] == PROTOCOL
        previous[key] = digest
        files.update(str((d/k).relative_to(ROOT)) for k in ("state.json","events.json","plan.json"))
        files.add(str((output(key,"verify")/"result.json").relative_to(ROOT)))
        if key == IDS[0] and idx < 3:
            files.update(str((output(key,"evaluate")/file).relative_to(ROOT))
                         for file in state["accepted"]["evaluate"]["hashes"] if file.startswith("dev_cap/"))
    jobs = schedule(idx)
    n = 10*sum(j["mode"]=="sort" for j in jobs)
    assert n == (40 if idx == 3 else 10)
    tasks = []
    for stage in STAGES:
        cost = dict(gpu_seconds=WALL[idx],episodes=n) if stage=="evaluate" else dict(cpu=1)
        names = ["result.json"]
        if stage=="fit":
            names.append("schedule.json")
        if stage=="evaluate":
            names.extend(outputs(jobs))
        tasks.append(dict(id=stage, needs=[s["id"] for s in tasks], script="src/hl_trial.py",
                          args=[stage], outputs=names, cost=cost, attempts=1))
    return dict(run_id=IDS[idx], inputs=sorted(files), tasks=tasks,
                budget=dict(cpu=4, episodes=n, gpu_seconds=WALL[idx]),
                campaign=dict(protocol=PROTOCOL, previous=previous, jobs=jobs))


def execute(idx, plan, stage, out):
    jobs = plan["campaign"]["jobs"]
    if stage == "unit":
        subprocess.run([sys.executable,"-B","-m","unittest","test_hl_policy","test_hl_score"],
                       check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        return dict(ok=True)
    if stage == "pilot":
        import numpy, scipy, cv2
        assert (ROOT/"runtime/isaac04/labenv/bin/python").is_file()
        assert not set(DEV) & set(TEST)
        assert all(j["seeds"] == DEV if idx<3 else set(j["seeds"]) <= set(TEST) for j in jobs)
        assert not any(Path(x).suffix in (".pt",".pth",".onnx",".safetensors") for x in plan["inputs"])
        return dict(numpy=numpy.__version__,scipy=scipy.__version__,opencv=cv2.__version__,
                    disjoint=True, networks=[], updates=0)
    if stage == "fit":
        save(out/"schedule.json",jobs)
        return dict(training=False, updates=0, policy_files={f:sha(ROOT/f) for f in plan["inputs"]
                    if f.startswith("src/hl_")}, schedule=sha(out/"schedule.json"))
    paths = {k:Path(v) for k,v in json.loads(os.environ["HJ_NEEDS"]).items()}
    sched = paths["fit"]/"schedule.json"
    assert read(sched) == jobs
    if stage == "evaluate":
        started = time.monotonic()
        subprocess.run(["timeout","-k","5",str(WALL[idx]-6),"bash","src/hl_launch.sh",
                        str(GPU),str(out),str(sched)],check=True)
        elapsed = time.monotonic()-started
        done = read(out/"hl_complete.json")
        assert done["schedule_sha"] == sha(sched) and done["gpu"] == str(GPU)
        assert [j["name"] for j in done["jobs"] if j["status"]=="done"] == [j["name"] for j in jobs]
        return dict(gpu_seconds=elapsed, jobs=done["jobs"], episodes=plan["budget"]["episodes"])
    assert stage == "verify"
    import hl_score
    data = paths["evaluate"]
    rows, caps = [], {}
    for j in jobs:
        folder = data/j["name"]
        if j["mode"] == "capture":
            caps[j["name"]] = hl_score.capture(folder,j["seeds"])
        else:
            anchor = Path(j["anchor_path"]) if "anchor_path" in j else data/j["anchor"]
            if j["anchor"] not in caps:
                caps[j["anchor"]] = hl_score.capture(anchor,j["seeds"])
                assert caps == read(output(IDS[0],"verify")/"result.json")["result"]["prefixes"]
            assert read(folder/"config.json")["job"]["variant"] == j["variant"]
            for r in hl_score.inspect(folder,anchor,j["seeds"]):
                rows.append(dict(panel=j["name"], variant=j["variant"], **r))
    assert len(rows)==len({(r["variant"],r["seed"]) for r in rows})==plan["budget"]["episodes"]
    return dict(rows=rows, prefixes=caps, success=sum(r["event"] for r in rows))


def export(key, approval):
    plan, state = sealed(key,approval)
    d = BASE/key
    files = [d/name for name in ("plan.json","state.json","events.json")]
    for stage,record in state["accepted"].items():
        folder = d/record["path"]
        files.append(folder/"receipt.json")
        files.extend(folder/"out"/n for n in record["hashes"] if n!="hl_sim.log")
    dest = ROOT/f"uploads/{key}_{approval}.zip"
    if not dest.exists():
        part = dest.with_suffix(".zip.part")
        with ZipFile(part,"x",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p in files:
                z.write(p,p.relative_to(d).as_posix())
        part.rename(dest)
    with ZipFile(dest) as z:
        assert z.testzip() is None and len(files)==len(z.namelist())
    print(sha(dest),dest.relative_to(ROOT))


def main():
    assert __debug__ and Path.cwd()==ROOT and (ROOT/"data").resolve()==Path("/data/hubo/maniparena")
    action = sys.argv[1]
    key = os.environ.get("HJ_RUN_ID") if "HJ_TASK_ID" in os.environ else sys.argv[2]
    idx = IDS.index(key)
    d = BASE/key
    if action=="freeze":
        plan = design(idx)
        print(json.dumps(dict(plan_sha256=runner.freeze(plan,d),budget=plan["budget"])))
    elif action=="run":
        assert runner.run(d,sys.argv[3])["status"]=="done"
    elif action=="export":
        export(key,sys.argv[3])
    else:
        assert action==os.environ["HJ_TASK_ID"] and action in STAGES
        out = Path(os.environ["HJ_TASK_DIR"])
        approval = os.environ["HJ_PLAN_SHA256"]
        assert out==output(key,action) and sha(d/"plan.json")==approval
        plan = read(d/"plan.json")["plan"]
        assert plan["campaign"]["protocol"]==PROTOCOL and plan["campaign"]["jobs"]==schedule(idx)
        result = execute(idx,plan,action,out)
        save(out/"result.json",dict(result=result,stage=action,plan=approval))


if __name__ == "__main__":
    main()
