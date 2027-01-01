"""One camera demonstration with a frozen checkpoint. No extra performance trial."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import hl_record_trial as movie
from hl_record import frame_name
from hl_trial import BASE, ROOT, local_dependencies, output, read, save, sha
from net_record import JOB, DINO, FIELDS, SEED, STEPS, inputs, wrist_name

KEY = "v057_net_movie"
LEFT = "v057_hl_movie"
LEFT_SHA = "1d6676f693be9094ad2101fff9eda4eab6479591ccb12293fd9a31d9878d3a5e"
PAIR_SHA = "0e9949a5c49c576ea49917b4913328880b6aefa5392f1d20acc7517f5bc8d6ba"
SECONDS = 780
BASE_PLAN = movie.design
BASE_TASK = movie.task
MODEL = ("weights/v056_fit112/R12_3072.pt","weights/v056_fit107/G6_3072.pt",
         "weights/v056_fit97/C101_3072.pt", DINO)


def design():
    plan = BASE_PLAN()
    files = set(plan["inputs"])
    files.update("src/"+f for f in ("net_record.py","net_record.sh","net_record_trial.py","test_net_record.py"))
    files.update(local_dependencies(files))
    pair = BASE/"v056_pair114"/"plan.json"
    assert sha(pair) == PAIR_SHA
    pinned = read(pair)["files"]
    assert pinned[MODEL[0]] == JOB["weights"]
    files.update(MODEL)
    files.update(p for p in pinned if p.startswith("cache/v056/reference90/"))
    for name in files.intersection(pinned):
        assert sha(ROOT/name) == pinned[name], name
    left = BASE/LEFT
    ledger = read(left/"state.json")
    assert ledger["status"] == "done" and ledger["plan_sha256"] == LEFT_SHA == sha(left/"plan.json")
    files.update(str(p.relative_to(ROOT)) for p in (pair, left/"state.json",left/"plan.json"))
    for name in ("result.json","state.npz","config.json"):
        path = output(LEFT,"evaluate")/name
        assert sha(path) == ledger["accepted"]["evaluate"]["hashes"][name]
        files.add(str(path.relative_to(ROOT)))
    item = read(output(LEFT,"evaluate")/"result.json")
    assert item["plan"] == LEFT_SHA and item["result"]["episodes"] == 1
    assert read(output(LEFT,"evaluate")/"config.json")["job"] == movie.JOB
    elapsed = plan["campaign"]["previous_gpu_seconds"] + item["result"]["gpu_seconds"]
    assert elapsed + SECONDS <= 3600 and plan["campaign"]["previous_episodes"]+2 <= 80
    for task in plan["tasks"]:
        task["script"] = "src/net_record_trial.py"
        if task["id"] == "evaluate":
            task["cost"]["gpu_seconds"] = SECONDS
            task["outputs"].extend(["network.npz","vision100.json"])
            task["outputs"].extend(wrist_name(q,i) for q in range(4,118) for i in (1,2))
    plan.update(run_id=KEY,inputs=sorted(files))
    plan["budget"]["gpu_seconds"] = SECONDS
    plan["campaign"].update(objective="Show R12 alongside the existing C camera stream at equal elapsed time",
        history=dict(left=LEFT_SHA,network=PAIR_SHA), job=JOB, previous_gpu_seconds=elapsed, previous_episodes=71,
        selection="R12 and T12 tied on pair114. Prefer R12 then seed 3072 by dev113 events.",
        hypothesis="Same physical layout and 590 control steps allow frame-aligned comparison",
        criterion="Compare post-warm object and arm positions, verify 590 frames, replay actor and rescore",
        pilot="Synthetic CPU inference, no training or Isaac episode",
        next="Offline comparison of one known layout only. No addition to evaluation statistics.")
    return plan


def verify(data):
    import cv2
    import numpy as np
    import torch
    import live113
    import sensor65
    import vision100

    with patch.object(movie,"JOB",JOB):
        report = movie.verify(data)
    report["variant"] = JOB["variant"]
    left = output(LEFT,"evaluate")
    assert read(left/"config.json")["objects"] == read(data/"config.json")["objects"]
    with np.load(data/"state.npz") as st, np.load(left/"state.npz") as other:
        def difference(key):
            a = (st[key][19,0]-other[key][19,0])
            return float(np.linalg.norm(a.reshape(2,7)[:,:3] if key == "arm" else a[:,:3],axis=-1).max()*1000)
        report["initial_mm"] = {k:difference(k) for k in ("arm","objects")}
        robot,prev = sensor65.measurements(*(st[k][15:585,0].reshape(114,5,14) for k in ("arm","commands")))
        issued = st["request"][20:,0].reshape(114,5,14)
    with np.load(data/"network.npz") as z:
        trace = {k:z[k] for k in z.files}
    assert set(trace) == {*FIELDS,"raw","affine"} and trace["views"].shape == (114,3,384)
    assert all(len(x) == 114 and np.isfinite(x).all() for x in trace.values())
    np.testing.assert_allclose(sensor65.wrist(trace["raw"]),issued,rtol=0,atol=1.e-7)
    for k,expected in (("robot",robot),("prev",prev)):
        np.testing.assert_allclose(trace[k],expected,rtol=0,atol=1.e-6)
    memory = vision100.Vision(JOB["fallback"])
    model = live113.load_actor(JOB)
    error = {"raw":0., "affine":0.}
    torch.set_num_threads(1)
    with torch.inference_mode():
        for q in range(118):
            front = cv2.imread(str(data/frame_name(5*q)))[:,:,::-1] if q else None
            context = memory.step(q,front)
            if q < 4:
                continue
            for i in (1,2):
                assert cv2.imread(str(data/wrist_name(q,i))) is not None
            for k,v in zip(("ids","skills","goals"),context):
                np.testing.assert_allclose(trace[k][q-4],v,rtol=0,atol=1.e-6)
            row = {k:trace[k][q-4:q-3] for k in FIELDS}
            raw,ref,*_ = live113.audited_step(model,inputs(row,"cpu"),None,"one")
            for k,v in (("raw",raw),("affine",ref)):
                delta = float(np.max(np.abs(trace[k][q-4]-v.numpy()[0])))
                error[k] = max(error[k],delta)
    assert memory.record()["decisions"] == read(data/"vision100.json")["decisions"]
    d = (trace["raw"]-trace["affine"]).reshape(-1,2,7)
    report.update(replay_max_abs=error, decisions=memory.decisions, packets=114,
                  mean_tcp_residual_mm=float(np.linalg.norm(d[...,:3],axis=-1).mean()*1000))
    return report


def task(stage,out):
    if stage == "unit":
        BASE_TASK(stage,out)
        subprocess.run([sys.executable,"-B","-m","unittest","test_net_record"],check=True)
        subprocess.run(["bash","-n","src/net_record.sh"],check=True)
        return dict(ok=True)
    if stage == "pilot":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        import live113
        import sensor65
        import numpy as np
        with torch.inference_mode():
            actor = live113.Actor(JOB,"cpu")
            dino = torch.jit.load(str(ROOT/DINO),map_location="cpu").eval()
            views = sensor65.visual(dino,[np.zeros((224,224,3),np.uint8)]*3,"cpu")
            z = np.zeros((1,2))
            x = inputs(dict(ids=z,skills=z,goals=np.zeros((1,2,4)),robot=np.zeros((1,5,28)),
                            prev=np.zeros((1,5,14)),views=views),"cpu")
            y = actor(**x)[0]
            assert tuple(y.shape) == (1,5,14) and torch.isfinite(y).all()
        return dict(slots=1,policy=JOB["key"],gpu=3,episodes=0)
    if stage == "fit":
        save(out/"schedule.json",JOB)
        return dict(training=False,updates=0,weights={k:sha(ROOT/k) for k in MODEL})
    paths = {k:Path(v) for k,v in json.loads(os.environ["HJ_NEEDS"]).items()}
    schedule = paths["fit"]/"schedule.json"
    assert read(schedule) == JOB
    if stage == "evaluate":
        begin = time.monotonic()
        subprocess.run(["timeout","-k","5",str(SECONDS-6),"bash","src/net_record.sh","3",
                        str(out),str(schedule)],check=True)
        elapsed = time.monotonic()-begin
        assert elapsed <= SECONDS and read(out/"hl_complete.json") == dict(job=JOB,frames=STEPS,gpu=3)
        return dict(episodes=1,gpu_seconds=elapsed,frames=STEPS)
    assert stage == "verify"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return verify(paths["evaluate"])


if __name__ == "__main__":
    with patch.object(movie,"KEY",KEY), patch.object(movie,"design",design), patch.object(movie,"task",task):
        movie.main()
