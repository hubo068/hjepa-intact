"""Replay both C controllers against recorded camera observations on CPU.

From the project root run python -B -m experiments follow_review.py. The first
135-step window and the whole rollout have distinct success criteria. A failed
post-step tolerance check stays in the output even if the two shifts coincide.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import hl_c
from hl_movie import BASE, TOTAL
from hl_policy import ARM, START, detect, locate
from hl_record import JOB, SEED, frame_name
from hl_review import CODE, check, digest, encode
import hl_score as h
import net_movie_review as prior
from net_verify import compare, runtime_projection
from shift50_record import EVENT
import shift_review as shared
import shift50_review as late


KEY = "v057_follow"
OLD_SHA = "3855a5346f2db5455ebb0c33bc27bb9468994e2032f72519b3fce7f92f392c9d"
STAGES = ("unit","pilot","fit","follow","verify")
LABELS = ("baseline","follow")


def records(z):
    """The old pair contains two takes, this run only the new C take."""
    frozen = json.loads(z.read("plan.json"))
    state = json.loads(z.read("state.json"))
    plan, stamp = frozen["plan"], digest(z.read("plan.json"))
    assert state["run_id"] == plan["run_id"] == KEY and state["status"] == "done"
    assert state["plan_sha256"] == stamp and state["events_sha256"] == digest(z.read("events.json"))
    assert state["owner"] is None and state["active"] is None and not any(state["remaining"].values())
    assert tuple(t["id"] for t in plan["tasks"]) == tuple(r["task"] for r in state["attempts"]) == STAGES
    assert set(state["accepted"]) == set(STAGES)
    events = json.loads(z.read("events.json"))
    assert all(e["run_id"] == KEY and e["version"] == stamp for e in events)
    assert events[-1]["state"] == "done" and events[-1]["completed"] == len(STAGES)
    inventory, results = {"plan.json","state.json","events.json"}, {}
    for t,r in zip(plan["tasks"],state["attempts"],strict=True):
        k = t["id"]
        item = state["accepted"][k]
        path = f"attempts/{k}/1"
        receipt = json.loads(z.read(path+"/receipt.json"))
        inventory.add(path+"/receipt.json")
        assert t["attempts"] == 1 and item["path"] == r["path"] == receipt["attempt"] == path
        assert r["result"] == receipt["result"] == "accepted" and receipt["plan"] == r["plan"] == stamp
        assert receipt["hashes"] == r["hashes"] == item["hashes"]
        assert set(t["outputs"]) == set(item["hashes"])
        for name,sha in item["hashes"].items():
            if k == "follow" and name == "hl_sim.log":
                continue
            key = path+"/out/"+name
            inventory.add(key)
            assert digest(z.read(key)) == sha, key
        data = json.loads(z.read(path+"/out/result.json"))
        assert data["plan"] == stamp and data["stage"] == k
        results[k] = data["result"]
    assert len(z.namelist()) == len(inventory) and set(z.namelist()) == inventory
    assert results["follow"]["frames"] == TOTAL and not results["fit"]["training"]
    assert plan["budget"]["episodes"] == results["follow"]["episodes"] == 1
    assert 0 < results["follow"]["gpu_seconds"] <= plan["budget"]["gpu_seconds"]
    return frozen,results


def verify_track(rows):
    """Bind each decision to the preceding observation, never a later frame."""
    by_color = {k:[] for k in range(3)}
    for q,row in enumerate(rows):
        record = row["meta"].get("tracking")
        if record is not None:
            assert record["step"] == q*5
            color = record["color"]
            assert isinstance(record["close"],bool)
            items = by_color[color]
            if items:
                assert items[-1]["mode"] not in ("close","abort") and items[-1]["step"]+5 == record["step"]
            else:
                assert q == START[color]
            items.append(record)
    return by_color


def gate(items,hand,request):
    """Independently reconstruct target age, alignment and the first jaw command."""
    assert items and items[-1]["mode"] in ("close","abort")
    seen = items[0]["step"]
    for rec in items:
        t = rec["step"]
        if rec["visible"] and not rec["pending"]:
            seen = t
        assert rec["age"]*5 == t-seen
        tip = h._tcp(hand[t-1:t].astype(float))[0]
        xy = float(np.linalg.norm(tip[:2]-rec["target"])*1000.)
        z = float(abs(tip[2]+.216)*1000.)
        np.testing.assert_allclose([xy,z],[rec["xy_mm"],rec["z_mm"]],atol=.001,rtol=0.)
        jaw = request[t:t+5,6]
        if rec["close"]:
            assert rec["mode"] == "close" and not rec["pending"] and t-seen <= 40
            assert xy <= 6. and z <= 5. and np.min(jaw) < 4.5
            return dict(step=t,first_request_step=t+int(np.flatnonzero(jaw<4.5)[0])+1,
                        target_xy_mm=(np.array(rec["target"])*1000.).tolist(),
                        last_accepted_step=seen,visible=rec["visible"],age_steps=t-seen,xy_mm=xy,z_mm=z)
        assert np.all(jaw == 4.5)
    assert items[-1]["mode"] == "abort"
    return None


def replay(z,prefix,data,home,rows):
    rule = hl_c.TrackingRule(home)
    # No image exists at step 0. Policy output is not executed until step 21.
    rule.history.append(None)
    errors = []
    for q in range(1,118):
        t = q*5
        rgb = shared.camera(z,prefix,t)
        # The online camera packet carries a float64 copy of the observation.
        # Only the sent command buffer is rounded to float32.
        raw,info = rule.step(q,rgb,np.array(rows[q]["obs"]),data["commands"][t-1].astype(np.float32))
        if q < 4:
            continue
        expected = rows[q]["meta"]
        for name in ("dispatch","targets"):
            assert info.get(name) == expected.get(name),(q,name)
        a,b = info.get("tracking"),expected.get("tracking")
        assert (a is None) == (b is None)
        if a is not None:
            assert set(a) == set(b)
            for name in a:
                if name in ("xy_mm","z_mm"):
                    np.testing.assert_allclose(a[name],b[name],atol=.001,rtol=0.)
                else:
                    assert a[name] == b[name],(q,name)
            candidate = detect(rgb)
            point = locate([candidate],a["color"],0)
            valid = point is not None and candidate[a["color"],0,2] >= .77
            assert bool(valid) == a["visible"]
            if valid:
                np.testing.assert_allclose(point,a["point"],atol=1.e-7,rtol=0.)
            else:
                assert a["point"] is None
        err = abs(raw-data["request"][t:t+5])
        assert err.shape == (5,14) and np.max(err) <= 1.e-6,(q,float(err.max()))
        errors.append(float(err.max()))
    assert len(errors) == 114
    records = verify_track(rows)
    gates = {}
    for j,name in enumerate(h.COLORS):
        hand = slice(7*ARM[j],7*ARM[j]+7)
        assert bool(records[j]) == rows[START[j]]["meta"]["targets"][j]
        gates[name] = gate(records[j],data["arm"][:,hand],data["request"][:,hand]) if records[j] else None
    return dict(packets=len(errors),max_abs=max(errors),gates=gates,
                tracking={name:records[j] for j,name in enumerate(h.COLORS)})


def held_spans(arm,red):
    """All physical holds, including holds that do not qualify as a transfer."""
    tip = h._tcp(arm[:,7:])
    center = h._center(red)
    held = ((center[:,2]-center[19,2] >= .020) &
            (np.linalg.norm(center-tip,axis=1) < .040) & (arm[:,13] < 3.2))
    ends = np.diff(np.r_[0,held[20:].astype(int),0])
    return [[int(a)+21,int(b)+20] for a,b in zip(np.flatnonzero(ends==1),np.flatnonzero(ends==-1),strict=True)]


def inspect(z,stage,folder,score,old=None):
    prefix = f"attempts/{stage}/1/out/"
    folder.mkdir(exist_ok=True,parents=True)
    for name in ("config.json","state.npz","tx62.npz","trace.jsonl","shift.json"):
        (folder/name).write_bytes(z.read(prefix+name))
    assert sorted(k for k in z.namelist() if k.startswith(prefix+"front/")) == [
        prefix+frame_name(i) for i in range(1,TOTAL+1)]
    rows = [json.loads(row) for row in z.read(prefix+"trace.jsonl").splitlines()]
    with patch.object(h,"N",1),runtime_projection():
        cfg,arrays,err = h._panel(folder,[SEED],TOTAL)
        targets,dispatches,_ = h._trace(folder,arrays,cfg["start"])
    assert cfg["job"] == JOB and targets[0] == score["targets"]
    assert score["variant"] == "C" and score["seed"] == SEED and score["frames"] == TOTAL
    data = {k:v[:,0] for k,v in arrays.items()}
    arm,obj,names,home = data["arm"],data["objects"],cfg["objects"],np.array(cfg["home"][0])
    physical = h._physical(arm,obj,names,home)
    assert bool(data["success"].any()) == score["native"]
    for key in ("event","home","picked","placed","intervals","passed","overlap_steps"):
        assert physical[key] == score["physical"][key],key
    projected = compare(data["request"].astype(np.float32),data["commands"])
    assert projected["after"] == 0. and projected["scalars"] == 7980
    coverage = h._coverage(data["request"][20:],data["commands"][20:],arm[20:])
    for key,value in coverage.items():
        np.testing.assert_allclose(value,score["coverage"][key],rtol=0.,atol=1.e-5)
    policy = (shared.rule_audit if old is None else replay)(z,prefix,data,home,rows)
    red = physical["movement"]["red"]
    # Use the same disturbed baseline on both sides. This delta measures the
    # change in policy, not the causal effect of moving the block.
    reference = data if old is None else old
    response = late.response(data,reference,names,red["close_step"])
    assert len(response["safety_edit_steps"]) == coverage["edit_steps"]
    if response["close"]:
        np.testing.assert_allclose(response["close"]["error_xy_mm"],red["close_xy_mm"],atol=1.e-5)
    event = json.loads(z.read(prefix+"shift.json"))
    with patch.object(shared,"EVENT",EVENT):
        shift = shared.displacement(event,obj,names)
    server = score["disturbance"]
    assert response["first_red_pick"] == server["first_red_pick"]
    np.testing.assert_allclose(shift["observed_xyz_mm"],server["jump_mm"],atol=1.e-5,rtol=0.)
    np.testing.assert_array_equal(shift["requested_mm"],server["command_mm"])
    assert shift["post_step_tolerance_mm"] == server["post_step_tolerance_mm"] == .2
    assert shift["post_step_within_tolerance"] == server["post_step_within_tolerance"]
    spans = held_spans(arm,obj[:,names.index("red_brick")])
    assert response["first_red_pick"] == next((a for a,b in spans if min(b,135)-a+1>=15),None)
    summary = dict(event=physical["event"],home=physical["home"],native=score["native"],red=red,
                   red_complete=bool(physical["intervals"]["red"]) and physical["placed"]["red"],
                   pieces=prior.pieces(arm,obj,names,physical),held_steps_red=spans,
                   policy=policy,dispatch=dispatches[0],shift=shift,coverage=coverage,response=response,
                   front_detection_xy_mm=late.visible(z,prefix),projection=projected,
                   native_error=err[0].tolist(),position_reference="disturbed original C")
    initial = dict(arm=arm[19],objects=dict(zip(names,obj[19],strict=True)))
    return summary,initial,data,names


def checker_inputs(z,out,summary,server):
    schedule = z.read("attempts/fit/1/out/schedule.json")
    (out/"events.json").write_bytes(z.read("events.json"))
    with patch.multiple(shared,KEY=KEY,video=SimpleNamespace(JOBS=LABELS),check=check):
        shared.reconcile(out,schedule,{v:summary[v]["event"] for v in LABELS},
                         {v:server[v]["physical"]["event"] for v in LABELS})
        shared.reconcile(out/"pickup",schedule,
                         {v:summary[v]["response"]["first_red_pick"] is not None for v in LABELS},
                         {v:server[v]["disturbance"]["first_red_pick"] is not None for v in LABELS})
        shared.reconcile(out/"red_complete",schedule,
                         {v:summary[v]["red_complete"] for v in LABELS},
                         {v:bool(server[v]["physical"]["intervals"]["red"]) and
                            server[v]["physical"]["placed"]["red"] for v in LABELS})
    check(out,"workflow-recheck","ops_check",dict(progress=dict(
        run_id=KEY,expected_version=digest(z.read("plan.json")),events="events.json",
        expected_total=len(STAGES),require_done=True,max_idle_s=3600,max_age_s=86400)))


def review(base=BASE):
    cv2.setNumThreads(1)
    out = base/KEY
    out.mkdir(exist_ok=True)
    old = base/late.video.ARCHIVE
    assert digest(old.read_bytes()) == OLD_SHA
    with ZipFile(old) as previous,ZipFile(base/(KEY+".zip")) as z:
        assert digest(previous.read("plan.json")) == late.PLAN_SHA
        pre = json.loads(previous.read("plan.json"))
        old_records = late.records(previous,pre,json.loads(previous.read("state.json")))
        frozen,stages = records(z)
        campaign = frozen["plan"]["campaign"]
        files = frozen["files"]
        schedule = dict(event=EVENT,policy="TrackingRule",baseline=late.PLAN_SHA,job=JOB)
        assert json.loads(z.read("attempts/fit/1/out/schedule.json")) == campaign["schedule"] == schedule
        assert json.loads(z.read("attempts/fit/1/out/job.json")) == JOB
        budget = frozen["plan"]["budget"]
        take = next(t for t in frozen["plan"]["tasks"] if t["id"] == "follow")
        assert budget["cpu"] == 4 and take["cost"] == dict(episodes=1,gpu_seconds=budget["gpu_seconds"])
        assert not campaign["blind_access"] and not campaign["training"] and campaign["retries"] == 0
        assert campaign["previous_episodes"] == 76
        elapsed = pre["plan"]["campaign"]["previous_gpu_seconds"]
        elapsed += sum(old_records[v]["gpu_seconds"] for v in ("c","r12"))
        assert elapsed == campaign["previous_gpu_seconds"] and elapsed <= 3600.
        assert all(files[k] == sha for k,sha in pre["files"].items())
        for name,sha in files.items():
            if name.startswith("runs/research/"+late.KEY+"/"):
                assert digest(previous.read(name.split("/",3)[-1])) == sha,name
            if name.startswith(("src/follow_","src/test_follow_")):
                local = "hl_c.py" if name == "src/follow_policy.py" else Path(name).name
                assert digest((CODE/local).read_bytes()) == sha,name
        policy = (CODE/"hl_c.py").read_bytes()
        assert files["src/follow_policy.py"] == stages["fit"]["policy"] == digest(policy)
        assert files["src/hl_c.py"] == digest(policy.partition(b"\n\nclass TrackingRule(")[0])
        scores = stages["verify"]
        summary = dict(run_id=KEY,plan_sha256=digest(z.read("plan.json")),baseline_plan=late.PLAN_SHA,
                       baseline_zip=OLD_SHA,episodes=1,gpu_seconds=stages["follow"]["gpu_seconds"],
                       previous_gpu_seconds=elapsed,previous_episodes=76,
                       additional_budget=frozen["plan"]["budget"])
        summary["baseline"],a,recording,names = inspect(previous,"c",out/"baseline",scores["baseline"])
        summary["follow"],b,_,other = inspect(z,"follow",out/"follow",scores["follow"],recording)
        assert names == other
        assert scores["baseline"]["physical"]["event"] == old_records["verify"]["C"]["physical"]["event"]
        summary["initial"] = prior.start_delta(a,b)
        summary["initial"]["direction"] = "follow minus baseline"
        assert summary["initial"]["all_objects_equal"] and summary["initial"]["full_arm_equal"]
        left,right = [summary[k]["shift"]["observed_xyz_mm"] for k in LABELS]
        np.testing.assert_allclose(left,right,atol=.2,rtol=0.)
        summary["same_measured_shift"] = left == right
        checker_inputs(z,out,summary,scores)
        (out/"review.json").write_text(encode(summary),encoding="utf8")
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    result = review()
    print(encode({k:dict(event=result[k]["event"],red=result[k]["red"],
                         pickup=result[k]["response"]["first_red_pick"]) for k in LABELS}))
