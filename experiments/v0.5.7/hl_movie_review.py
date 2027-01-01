"""Bind the new recording to its sealed policy and recompute actions and score offline."""
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import hl_c
import hl_score
from hl_movie import BASE, PREFIX, RUN, TOTAL, frames
from hl_record import JOB, SEED
from hl_review import CODE, check, digest, encode


def verify(z, out):
    def read(name):
        return json.loads(z.read(name))

    plan = read("plan.json")
    stamp = digest(z.read("plan.json"))
    state = read("state.json")
    assert state["plan_sha256"] == stamp and state["run_id"] == plan["plan"]["run_id"] == RUN
    assert state["status"] == "done" and not any(state["remaining"].values())
    assert plan["plan"]["campaign"]["job"] == JOB and state["events_sha256"] == digest(z.read("events.json"))
    for key,h in plan["files"].items():
        if key.startswith(("src/hl_","src/test_hl_")):
            assert digest((CODE/Path(key).name).read_bytes()) == h, key
    results = {}
    for task in plan["plan"]["tasks"]:
        name = task["id"]
        record = state["accepted"][name]
        path = record["path"]
        receipt = read(path+"/receipt.json")
        assert receipt["plan"] == stamp and receipt["result"] == "accepted"
        assert receipt["hashes"] == record["hashes"] and set(record["hashes"]) == set(task["outputs"])
        for file,h in record["hashes"].items():
            if file != "hl_sim.log":
                assert digest(z.read(path+"/out/"+file)) == h, file
        value = read(path+"/out/result.json")
        assert value["stage"] == name and value["plan"] == stamp
        results[name] = value["result"]
    assert not results["fit"]["training"] and results["evaluate"]["episodes"] == 1
    elapsed = results["evaluate"]["gpu_seconds"]
    total = elapsed + plan["plan"]["campaign"]["previous_gpu_seconds"]
    assert elapsed <= plan["plan"]["budget"]["gpu_seconds"] and total <= 3600
    cfg = read(PREFIX+"config.json")
    assert cfg["job"] == JOB and abs(cfg["dt"]-1/30) < 1.e-7
    with np.load(BytesIO(z.read(PREFIX+"state.npz"))) as data:
        arm,objects = data["arm"][:,0],data["objects"][:,0]
        assert len(arm) == TOTAL and not data["done"].any()
        requested,issued = data["request"][:,0],data["commands"][:,0]
        with np.load(BytesIO(z.read(PREFIX+"tx62.npz"))) as tx, patch.object(hl_score,"N",1):
            np.testing.assert_array_equal(tx["command_sent"][:,0],issued)
            hl_score._native(tx["native_action"],tx["command_sent"],data["links"][:,:,0])
    home = np.array(cfg["home"][0])
    phys = hl_score._physical(arm,objects,cfg["objects"],home)
    result = results["verify"]
    for key in ("event","placed","home","intervals","picked"):
        assert result["physical"][key] == phys[key]
    # No step-zero RGB is archived. Warmup is external and the first decision uses steps 10,15,20.
    policy = hl_c.Rule(home)
    policy.history.append(None)
    replayed = 0
    images = []
    for step,bgr in enumerate(frames(z),1):
        if step in (1,100,150,200,280,340,425,480,540,590):
            filename = f"{step:04d}.jpg"
            (out/filename).write_bytes(z.read(PREFIX+"front/"+filename))
            images.append(dict(path=filename,width=1280,height=720))
        if step % 5 or step == TOTAL:
            continue
        cmd,_ = policy.step(step//5,bgr[:,:,::-1],arm[step-1],issued[step-1])
        if step >= 20:
            np.testing.assert_allclose(cmd,requested[step:step+5],atol=1.e-6,rtol=0.)
            replayed += 1
    assert replayed == 114
    schedule = z.read("attempts/fit/1/out/schedule.json")
    assert json.loads(schedule) == JOB
    (out/"schedule.json").write_bytes(schedule)
    (out/"events.json").write_bytes(z.read("events.json"))
    key = str(SEED)
    meta = dict(id=key,run_id=RUN,input_sha256=digest(schedule),status="ok")
    for filename, item in (("physical.jsonl",phys),("results.jsonl",result["physical"])):
        (out/filename).write_text(encode(dict(meta,score=int(item["event"])))+"\n",encoding="utf8")
    shards = {"physical.jsonl":digest((out/"physical.jsonl").read_bytes())}
    (out/"shards.json").write_text(encode(dict(shards=shards)),encoding="utf8")
    check(out,"research-replay","research_check",dict(experiment=dict(
        run_id=RUN,input="schedule.json",input_sha256=digest(schedule),expected_ids=[key],
        shards="shards.json",results="results.jsonl",min_score=0,max_score=1)))
    check(out,"workflow-recheck","ops_check",dict(progress=dict(
        run_id=RUN,expected_version=stamp,events="events.json",expected_total=5,
        require_done=True,max_idle_s=3600,max_age_s=86400)))
    check(out,"deliverable-check","media_check",dict(images=images))
    return dict(run_id=RUN,plan=stamp,seconds=elapsed,combined_seconds=total,packets=replayed,
                seed=SEED,event=phys["event"],home=phys["home"],placed=phys["placed"],
                intervals=phys["intervals"],coverage=result["coverage"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    out = BASE/RUN
    out.mkdir(exist_ok=True)
    with ZipFile(BASE/(RUN+".zip")) as z:
        summary = verify(z,out)
    (out/"review.json").write_text(encode(summary),encoding="utf8")
    print(encode(summary))
