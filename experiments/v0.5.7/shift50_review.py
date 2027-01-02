"""Replay the step-50 pair locally. No simulator or model is loaded.

Run python -B -m experiments shift50_review.py after exporting the three videos,
or pass --physics-only while encoding. The original step-26 files are read-only.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import hl_movie as movie
from hl_policy import detect, locate
from hl_record import SEED
from hl_review import CODE, check, digest, encode
import hl_score as h
import net_movie_review as prev
import shift_review as early
from shift50_record import EVENT, KEY, SCHEDULE
import shift50_video as video


PLAN_SHA = "07878c83e50d01cf47673af2d6d1d74f00b73238dfa3d4440b6441950ff2b504"
STAGES = ("unit","pilot","fit","c","r12","verify")
SAMPLES = (1,20,30,35,36,45,49,50,51,55,65,75,80,83,84,85,105,120,135,160,225,340,480,590)
ORIGINAL_RESPONSE = early.response


def records(z, frozen, state):
    """Cross-check each committed output and receipt against the frozen manifest."""
    stamp = digest(z.read("plan.json"))
    assert state["plan_sha256"] == stamp and state["events_sha256"] == digest(z.read("events.json"))
    assert state["run_id"] == frozen["plan"]["run_id"] == KEY and state["status"] == "done"
    assert not any(state["remaining"].values()) and not state["active"] and state["owner"] is None
    assert tuple(t["id"] for t in frozen["plan"]["tasks"]) == STAGES
    assert tuple(r["task"] for r in state["attempts"]) == STAGES
    assert set(state["accepted"]) == set(STAGES)
    events = json.loads(z.read("events.json"))
    assert all(e["run_id"] == KEY and e["version"] == stamp for e in events)
    assert events[-1]["completed"] == len(STAGES) and events[-1]["state"] == "done"
    members = {"state.json","plan.json","events.json"}
    results = {}
    for task,attempt in zip(frozen["plan"]["tasks"],state["attempts"],strict=True):
        stage = task["id"]
        record = state["accepted"][stage]
        root = record["path"]
        assert root == attempt["path"] == f"attempts/{stage}/1"
        members.add(root+"/receipt.json")
        receipt = json.loads(z.read(root+"/receipt.json"))
        assert receipt["attempt"] == root and receipt["plan"] == attempt["plan"] == stamp
        assert receipt["result"] == attempt["result"] == "accepted"
        assert record["hashes"] == receipt["hashes"] == attempt["hashes"]
        assert set(record["hashes"]) == set(task["outputs"])
        for name,sha in record["hashes"].items():
            if name == "hl_sim.log" and stage in ("c","r12"):
                continue
            path = root+"/out/"+name
            members.add(path)
            assert digest(z.read(path)) == sha, path
        output = json.loads(z.read(root+"/out/result.json"))
        assert output["plan"] == stamp and output["stage"] == stage
        item = results[stage] = output["result"]
        if stage in ("c","r12"):
            assert item["episodes"] == task["cost"]["episodes"] == 1
            assert item["frames"] == movie.TOTAL and 0 < item["gpu_seconds"] <= task["cost"]["gpu_seconds"]
    assert len(members) == len(z.namelist()) and members == set(z.namelist())
    return results


def archive(z):
    meta = video.metadata(z)
    frozen = json.loads(z.read("plan.json"))
    state = json.loads(z.read("state.json"))
    plan = frozen["plan"]
    assert digest(z.read("plan.json")) == PLAN_SHA
    assert meta["seed"] == SEED and meta["run_id"] == KEY and meta["plan_sha256"] == state["plan_sha256"]
    assert meta["step"] == EVENT["step"] == 50 and meta["delta_m"] == [0.,.03,0.]
    assert SCHEDULE == dict(early.SCHEDULE,step=50)
    prev.check_source_files(frozen)
    for name, sha in frozen["files"].items():
        if name.startswith(("src/shift","src/test_shift")):
            assert digest((CODE/Path(name).name).read_bytes()) == sha, name
    stages = records(z,frozen,state)
    assert set(stages["verify"]) == set(video.JOBS) == {"C","R12"}
    assert not stages["fit"]["training"] and stages["fit"]["updates"] == 0
    for name,sha in stages["fit"]["weights"].items():
        assert frozen["files"][name] == sha
    assert stages["fit"]["weights"]["weights/v056_fit112/R12_3072.pt"] == SCHEDULE["R12"]["weights"]
    for v,(name,sha) in early.BASELINES.items():
        source = "v057_hl_movie" if v=="C" else "v057_net_movie"
        assert frozen["files"][f"runs/research/{source}/{movie.PREFIX}state.npz"] == sha, name
        assert json.loads(z.read(f"attempts/fit/1/out/{v.lower()}.json")) == SCHEDULE[v]
    campaign = plan["campaign"]
    assert campaign["schedule"] == SCHEDULE == json.loads(z.read("attempts/fit/1/out/schedule.json"))
    assert campaign["early_plan"] == frozen["files"]["runs/research/v057_shift/plan.json"]
    assert campaign["early_audit"] == frozen["files"]["runs/research/v057_shift_audit/plan.json"]
    assert campaign["early_audit"] == early.video.AUDIT_SHA
    elapsed = sum(stages[k]["gpu_seconds"] for k in ("c","r12"))
    total = campaign["previous_gpu_seconds"]+elapsed
    assert plan["budget"]["episodes"] == 2 and elapsed <= plan["budget"]["gpu_seconds"]
    assert campaign["previous_episodes"] == 74 and total <= 3600
    assert campaign["previous_gpu_seconds"]+plan["budget"]["gpu_seconds"] <= 3600
    return stages,dict(meta,episodes=2,gpu_seconds=elapsed,cumulative_gpu_seconds=total,
                       cumulative_episodes=campaign["previous_episodes"]+2,
                       verification=dict(status=state["status"],accepted=len(stages),
                                         events_sha256=state["events_sha256"]))


def visible(z,prefix):
    """Offline observations only. A missing detection may reflect occlusion."""
    samples = {}
    for step in (20,30,35,45,49,50,51,55,60):
        xy = locate([detect(early.camera(z,prefix,step))],0,0)
        samples[str(step)] = None if xy is None else (xy*1000.).tolist()
    return samples


def response(trial,old,names,close):
    """Use the same lift, first-hold, closure and contact diagnostics as step 26."""
    with patch.object(early,"EVENT",EVENT):
        report = ORIGINAL_RESPONSE(trial,old,names,close)
    step = EVENT["step"]
    # The step-50 shift occurs during execution of packet 46–50. Its last
    # command is already fixed, so the first new action could be step 51.
    tcp = {k:h._tcp(trial[k][:,7:]).astype(float)*1000 for k in ("arm","request","commands")}
    delta = {k:a-h._tcp(old[k][:,7:]).astype(float)*1000 for k,a in tcp.items()}
    block = names.index("red_brick")
    center = h._center(trial["objects"][:,block])*1000
    prior = h._center(old["objects"][:,block])*1000
    tip = tcp["arm"]
    report["reach_before_mm"] = float(np.linalg.norm(tip[step-2]-tip[19]))
    # A displaced hand can result from the interaction with the object even
    # when the requested and sent trajectories are completely unchanged.
    report["red_window_vs_baseline"] = {}
    for key,a in delta.items():
        changed = np.flatnonzero((trial[key][20:135] != old[key][20:135]).any(axis=1))
        report["red_window_vs_baseline"][key] = dict(
            different_steps=int(len(changed)),first_different_step=int(changed[0])+21 if len(changed) else None,
            peak_tcp_deviation_mm=float(np.linalg.norm(a[20:135],axis=1).max()))
    report["safety_edit_steps"] = (np.flatnonzero(
        (abs(trial["request"][20:]-trial["commands"][20:])>1.e-6).any(axis=1))+21).tolist()

    def sample(t):
        i = t-1
        return dict(step=t,actual_dy_mm=float(delta["arm"][i,1]),
                    requested_dy_mm=float(delta["request"][i,1]),sent_dy_mm=float(delta["commands"][i,1]),
                    brick_dy_mm=float(center[i,1]-prior[i,1]),
                    error_xy_mm=float(np.linalg.norm(tip[i,:2]-center[i,:2])),
                    error_z_mm=float(tip[i,2]-center[i,2]),
                    baseline_error_xy_mm=float(np.linalg.norm((tip-delta["arm"])[i,:2]-prior[i,:2])),
                    distance_to_pre_shift_xy_mm=float(np.linalg.norm(tip[i,:2]-center[step-2,:2])),
                    distance_to_post_shift_xy_mm=float(np.linalg.norm(tip[i,:2]-center[step-1,:2])))

    report["checkpoints"] = [sample(t) for t in (35,45,49,50,51,55,60,65,66,70,75,80,83,84,85)]
    end = min((close or 136)-1,135)
    report["before_close"] = window = dict(first_step=step+1,last_step=end)
    if end > step:
        for key,a in delta.items():
            y = a[step:end,1]
            window[key] = dict(min_dy_mm=float(y.min()),max_dy_mm=float(y.max()),
                               max_abs_dy_mm=float(abs(y).max()),
                               first_15mm_step=prev.first_run(y>=15.,1,0))
            if window[key]["first_15mm_step"] is not None:
                window[key]["first_15mm_step"] += step
    return report


def policy_evidence(summary):
    """Keep observations separate from conclusions about which model adapted."""
    c,r = summary["C"],summary["R12"]
    assert c["policy"]["recheck_step"] == 35 < EVENT["step"]
    recheck = c["policy"]["recheck"]
    assert recheck["color"] == 0 and len(recheck["points"]) == 2
    goals = np.array(r["policy"]["pick_target_xy_mm"])
    assert goals.shape == (23,2) and np.isfinite(goals).all()
    np.testing.assert_allclose(goals[0],np.array(r["dispatch"]["pick"])*1000.,rtol=0.,atol=.001)
    return dict(recheck_updated=recheck["updated"] is not None,
                r12_pick_goal_max_change_mm=float(np.linalg.norm(goals-goals[0],axis=1).max()),
                first_packet_after_shift=[51,55])


def checker_inputs(z,out,summary,scores):
    schedule = z.read("attempts/fit/1/out/schedule.json")
    (out/"events.json").write_bytes(z.read("events.json"))
    with patch.multiple(early,KEY=KEY,video=video,check=check):
        early.reconcile(out,schedule,{k:summary[k]["event"] for k in video.JOBS},
                        {k:scores[k]["physical"]["event"] for k in video.JOBS})
        early.reconcile(out/"pickup",schedule,
                        {k:summary[k]["response"]["first_red_pick"] is not None for k in video.JOBS},
                        {k:scores[k]["disturbance"]["first_red_pick"] is not None for k in video.JOBS})
    check(out,"workflow-recheck","ops_check",dict(progress=dict(
        run_id=KEY,expected_version=digest(z.read("plan.json")),events="events.json",
        expected_total=len(STAGES),require_done=True,max_idle_s=3600,max_age_s=86400)))


def review(base,physics_only=False):
    cv2.setNumThreads(1)
    out = base/KEY
    out.mkdir(exist_ok=True)
    with ZipFile(base/video.ARCHIVE) as z:
        stages,summary = archive(z)
        start = {}
        # Scope the data source and timing to these calls only. The original
        # step-26 archive and its separate CPU ledger are never rewritten.
        with patch.multiple(early,EVENT=EVENT,SCHEDULE=SCHEDULE,video=video,response=response,visible=visible):
            for v in video.JOBS:
                summary[v],start[v] = early.inspect(z,base,out/v,v,stages["verify"][v])
                summary[v]["seconds"] = stages[v.lower()]["gpu_seconds"]
                assert len(summary[v]["response"]["safety_edit_steps"]) == summary[v]["coverage"]["edit_steps"]
        summary["initial"] = prev.start_delta(start["C"],start["R12"])
        assert summary["initial"]["all_objects_equal"] and summary["initial"]["full_arm_equal"]
        assert summary["C"]["policy"]["recheck"] == stages["verify"]["C"]["disturbance"]["red_recheck_at_35"]
        summary["policy_evidence"] = policy_evidence(summary)
        summary["verification"]["post_step_within_tolerance"] = {
            v:summary[v]["shift"]["post_step_within_tolerance"] for v in video.JOBS}
        left,right = (summary[v]["shift"]["observed_xyz_mm"] for v in ("C","R12"))
        np.testing.assert_allclose(left,right,atol=.2,rtol=0.)
        summary["verification"]["same_measured_shift"] = left == right
        checker_inputs(z,out,summary,stages["verify"])
        (out/"physics.json").write_text(encode(summary),encoding="utf8")
        if not physics_only:
            with patch.multiple(early,video=video,SAMPLES=SAMPLES):
                summary["video"] = early.films(z,base,out)
            (out/"review.json").write_text(encode(summary),encoding="utf8")
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    parser = ArgumentParser()
    parser.add_argument("--physics-only",action="store_true")
    result = review(movie.BASE,parser.parse_args().physics_only)
    print(encode({v:dict(event=result[v]["event"],shift=result[v]["shift"],
                         close=result[v]["response"]["close"],pickup=result[v]["response"]["first_red_pick"])
                  for v in video.JOBS}))
