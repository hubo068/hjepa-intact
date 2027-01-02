"""Verify paired 30 mm displacements and all three films without running Isaac.

Run python -B -m experiments shift_review.py after shift_video.py. Pass
--physics-only for early checks while the movies are still being encoded.
"""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import json
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import hl_c
import hl_movie as movie
from hl_policy import detect, locate
from hl_record import SEED, frame_name
from hl_review import CODE, check, digest, encode
import hl_score as h
import net_movie_review as prev
from net_verify import compare, runtime_projection
from shift_record import EVENT, KEY, SCHEDULE
import shift_video as video


BASELINES = {
    "C": ("v057_hl_movie.zip", "a152920f1c48f26c53332ba796ea37cc0996065878c4f0933cf5b294bc4d8e82"),
    "R12": ("v057_net_verify.zip", "7d7733a1c5c7842f770953a3008c12016804089a8a80ef458f879a93c51b6922"),
}
SAMPLES = (1,20,25,26,27,30,35,40,55,70,80,84,105,120,135,160,225,340,480,590)
AUDIT = "v057_shift_audit"
FAILED = "attempts/verify/1/"
AUDIT_FILES = ("plan.json","state.json","events.json",FAILED+"receipt.json",FAILED+"out/result.json")


def verification(z,state):
    """The captured pair failed its original post-step test. Preserve both ledgers."""
    assert state["status"] == "blocked" and "verify" not in state["accepted"]
    failed = [row for row in state["attempts"] if row["task"] == "verify"]
    assert len(failed) == 1 and failed[0]["path"] == FAILED[:-1] and failed[0]["result"] == "failed"
    receipt = json.loads(z.read(FAILED+"receipt.json"))
    assert receipt["plan"] == state["plan_sha256"] and receipt["result"] == "failed"
    assert receipt["attempt"] == FAILED[:-1] and z.read(FAILED+"log.txt")
    assert FAILED+"out/result.json" not in z.namelist()
    events = json.loads(z.read("events.json"))
    assert all(e["run_id"] == KEY and e["version"] == state["plan_sha256"] for e in events)
    assert events[-1]["completed"] == 5 and events[-1]["state"] == "running"
    audit = json.loads(z.read("audit/state.json"))
    assert audit["run_id"] == AUDIT and audit["status"] == "done"
    assert audit["plan_sha256"] == digest(z.read("audit/plan.json"))
    assert audit["events_sha256"] == digest(z.read("audit/events.json"))
    assert set(audit["accepted"]) == {"verify"} and not any(audit["remaining"].values())
    return dict(original_status=state["status"],original_accepted=5,original_verify=receipt["result"],
                original_events_sha256=digest(z.read("events.json")),
                failed_log_sha256=digest(z.read(FAILED+"log.txt")),
                failed_receipt_sha256=digest(z.read(FAILED+"receipt.json")),
                audit_run_id=AUDIT,audit_plan_sha256=audit["plan_sha256"],audit_status=audit["status"])


def archive(z):
    meta = video.metadata(z)
    frozen = json.loads(z.read("plan.json"))
    state = json.loads(z.read("state.json"))
    plan = frozen["plan"]
    assert meta["seed"] == SEED and meta["run_id"] == KEY
    assert meta["step"] == EVENT["step"] == 26 and meta["delta_m"] == [0.,.03,0.]
    records = verification(z,state)
    assert not any(state["remaining"].values()) and not state["active"]
    prev.check_source_files(frozen)
    for name, expected in frozen["files"].items():
        if name.startswith(("src/shift_", "src/test_shift_")):
            assert digest((CODE/Path(name).name).read_bytes()) == expected
    assert frozen["files"]["weights/v056_fit112/R12_3072.pt"] == SCHEDULE["R12"]["weights"]
    stages, expected = {}, {"events.json","state.json","plan.json"}
    expected.update((FAILED+"receipt.json",FAILED+"log.txt"))
    expected.update("audit/"+name for name in AUDIT_FILES)
    elapsed = 0.
    for task in plan["tasks"]:
        k = task["id"]
        if k == "verify":
            stages[k] = video.audit(z)
            continue
        entry = state["accepted"][k]
        root = entry["path"]
        assert k not in stages and root == f"attempts/{k}/1"
        receipt = json.loads(z.read(root+"/receipt.json"))
        assert receipt["attempt"] == root and receipt["plan"] == meta["plan_sha256"]
        assert receipt["result"] == "accepted" and receipt["hashes"] == entry["hashes"]
        assert set(entry["hashes"]) == set(task["outputs"])
        expected.add(root+"/receipt.json")
        for name, sha in entry["hashes"].items():
            if name == "hl_sim.log" and k in ("c","r12"):
                continue
            path = root+"/out/"+name
            expected.add(path)
            assert digest(z.read(path)) == sha, path
        result = json.loads(z.read(root+"/out/result.json"))
        assert result["plan"] == meta["plan_sha256"] and result["stage"] == k
        stages[k] = result["result"]
        if k in ("c","r12"):
            item = stages[k]
            assert item["episodes"] == 1 and item["frames"] == 590
            assert 0 < item["gpu_seconds"] <= task["cost"]["gpu_seconds"]
            elapsed += item["gpu_seconds"]
    assert set(stages)-{"verify"} == set(state["accepted"]) and set(z.namelist()) == expected
    assert set(stages["verify"]) == set(video.JOBS) and not stages["fit"]["training"]
    for name, sha in stages["fit"]["weights"].items():
        assert frozen["files"][name] == sha
    for v in video.JOBS:
        assert json.loads(z.read(f"attempts/fit/1/out/{v.lower()}.json")) == SCHEDULE[v]
    assert json.loads(z.read("attempts/fit/1/out/schedule.json")) == SCHEDULE
    assert plan["budget"]["episodes"] == 2 and elapsed <= plan["budget"]["gpu_seconds"]
    campaign = plan["campaign"]
    assert campaign["schedule"] == SCHEDULE
    for v,(_,sha) in BASELINES.items():
        source = "v057_hl_movie" if v=="C" else "v057_net_movie"
        assert frozen["files"][f"runs/research/{source}/{movie.PREFIX}state.npz"] == sha
    total = campaign["previous_gpu_seconds"] + elapsed
    assert total <= 3600 and campaign["previous_episodes"] == 72
    return stages,dict(meta,verification=records,episodes=2,gpu_seconds=elapsed,cumulative_gpu_seconds=total,
                       cumulative_episodes=campaign["previous_episodes"]+2)


def displacement(event, obj, names):
    """Compare the one-time world-frame write against the measured step boundary."""
    assert all(event[k] == v for k,v in EVENT.items())
    before, requested = (np.array(event[key],float) for key in ("before","requested"))
    assert before.shape == requested.shape == (7,) and np.isfinite([before,requested]).all()
    np.testing.assert_array_equal(requested[3:],before[3:])
    np.testing.assert_allclose(requested[:3]-before[:3],EVENT["delta_m"],rtol=0.,atol=1.e-7)
    pre = EVENT["step"]-2
    i = names.index("red_brick")
    np.testing.assert_allclose(before,obj[pre,i,:7],rtol=0.,atol=1.e-6)
    delta = (obj[pre+1,:,:3]-obj[pre,:,:3])*1000.
    within = bool(np.allclose(delta[i],[0.,30.,0.],rtol=0.,atol=.2))
    red = h._center(obj[:,i])
    return dict(before_step=pre+1,after_step=pre+2,requested_mm=((requested[:3]-before[:3])*1000.).tolist(),
                post_step_within_tolerance=within,post_step_tolerance_mm=.2,
                observed_xyz_mm=delta[i].tolist(),observed_norm_mm=float(np.linalg.norm(delta[i])),
                center_xyz_mm=((red[pre+1]-red[pre])*1000.).tolist(),
                other_max_mm=float(np.linalg.norm(np.delete(delta,i,axis=0),axis=1).max()),
                tracking_residual_mm=float(np.linalg.norm(delta[i]-np.asarray(EVENT["delta_m"])*1000.)))


def baseline(base, variant, names):
    """Use the same policy's prior movie as a descriptive, unperturbed comparator."""
    name, expected = BASELINES[variant]
    with ZipFile(base/name) as z:
        cfg = json.loads(z.read(movie.PREFIX+"config.json"))
        assert cfg["job"] == SCHEDULE[variant] and cfg["objects"] == names
        raw = z.read(movie.PREFIX+"state.npz")
        assert digest(raw) == expected
        with np.load(BytesIO(raw),allow_pickle=False) as f:
            return {k:f[k][:,0] for k in ("arm","objects","commands","request")}


def response(trial, old, names, close):
    """Same-step right TCP displacement relative to the unperturbed take, in mm.

    Compare raw, sent and observed positions separately. The pre-close command
    is distinct from the block's movement through contact with the gripper.
    """
    def tcp(data,k):
        return h._tcp(data[k][:,7:]).astype(float)*1000.

    def center(data):
        return h._center(data["objects"][:,names.index("red_brick")])*1000.

    delta = {k:tcp(trial,k)-tcp(old,k) for k in ("arm","commands","request")}
    actual, prior = center(trial), center(old)
    tip, old_tip = tcp(trial,"arm"), tcp(old,"arm")
    disturbed = EVENT["step"]-1

    def sample(step):
        i = step-1
        return dict(step=step,actual_dy_mm=float(delta["arm"][i,1]),
                    requested_dy_mm=float(delta["request"][i,1]),sent_dy_mm=float(delta["commands"][i,1]),
                    brick_dy_mm=float(actual[i,1]-prior[i,1]),
                    error_xy_mm=float(np.linalg.norm(tip[i,:2]-actual[i,:2])),
                    error_z_mm=float(tip[i,2]-actual[i,2]),
                    baseline_error_xy_mm=float(np.linalg.norm(old_tip[i,:2]-prior[i,:2])),
                    distance_to_pre_shift_xy_mm=float(np.linalg.norm(tip[i,:2]-actual[disturbed-1,:2])),
                    distance_to_post_shift_xy_mm=float(np.linalg.norm(tip[i,:2]-actual[disturbed,:2])))

    red = trial["arm"][:,13] < 3.2
    closes = (np.flatnonzero(red[20:290] & ~red[19:289])+21).tolist()
    assert close == (closes[0] if closes else None)
    z = actual[:,2]-actual[19,2]
    held = (z >= 20.) & (np.linalg.norm(actual-tip,axis=1)<40.) & red
    pickup = prev.first_run(held[:135],15,20)
    reach = float(np.linalg.norm(tip[24]-tip[19]))
    initial = trial["objects"][19,:,:3]-old["objects"][19,:,:3]
    # Additional descriptive timing only. Stop at the scheduled end of approach,
    # before finger contact can move the block or deflect the hand.
    approach = {}
    for k,v in delta.items():
        dy = v[disturbed:55,1]
        half = np.flatnonzero(dy>=15.)
        approach[k] = dict(max_dy_mm=float(dy.max()),
                           first_15mm_step=None if not len(half) else int(half[0])+disturbed+1)
    return dict(baseline_prefix_max_mm={k:float(np.linalg.norm(v[:disturbed],axis=1).max())
                                        for k,v in delta.items()},
                approach_to_step_55=approach,
                pre_shift_brick_gap_mm=float(np.linalg.norm((actual-prior)[disturbed-1])),
                red_close_steps=closes,close=sample(close) if close else None,
                red_window_pickup_15=prev.when(pickup),red_window_peak_lift_mm=float(z[20:135].max()),
                first_red_pick=pickup,reach_before_mm=reach,tcp_change_at_80_mm=delta["arm"][79].tolist(),
                original_layout_gap_mm=float(np.linalg.norm(initial,axis=1).max()*1000),
                checkpoints=[sample(t) for t in (25,26,30,35,36,40,45,50,55,60,65,70,75,80,85)])


def camera(z, prefix, step):
    return cv2.imdecode(np.frombuffer(z.read(prefix+frame_name(step)),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]


def visible(z, prefix):
    # Test what a front-camera locator could see. These extra samples are offline.
    samples = {}
    for step in range(25,36):
        xy = locate([detect(camera(z,prefix,step))],0,0)
        samples[str(step)] = None if xy is None else (xy*1000.).tolist()
    return samples


def rule_audit(z, prefix, data, home, rows):
    rule = hl_c.Rule(home)
    rule.history.append(None)
    packets = 0
    recheck = None
    for q in range(1,118):
        s = q*5
        raw, info = rule.step(q,camera(z,prefix,s),data["arm"][s-1],data["commands"][s-1].astype(np.float32))
        if q < 4:
            continue
        np.testing.assert_allclose(raw,data["request"][s:s+5],rtol=0.,atol=1.e-6)
        packets += 1
        if q == 7:
            recheck = info.get("recheck")
            assert recheck == rows[q]["meta"].get("recheck")
    assert packets == 114
    return dict(packets=packets,recheck_step=35,recheck=recheck)


def network_audit(z, prefix, data, scored):
    with patch.object(movie,"PREFIX",prefix):
        report = prev.network_audit(z,data["arm"],data["commands"],data["request"])
    for k in ("targets","packets","decisions"):
        assert report[k] == scored[k]
    with np.load(BytesIO(z.read(prefix+"network.npz")),allow_pickle=False) as ar:
        # Red dispatch starts at q=4. The first 23 packets have the pick token.
        report["pick_target_xy_mm"] = (ar["goals"][:23,1,:2]*1000.).tolist()
    report["replay_max_abs"] = scored["replay_max_abs"]
    return report


def inspect(z, base, folder, variant, scored):
    prefix,_ = video.source(z,variant)
    folder.mkdir(exist_ok=True)
    for name in ("config.json","state.npz","tx62.npz","trace.jsonl","shift.json"):
        (folder/name).write_bytes(z.read(prefix+name))
    rows = [json.loads(s) for s in (folder/"trace.jsonl").read_text().splitlines()]
    with patch.object(h,"N",1), runtime_projection():
        cfg,arrays,_ = h._panel(folder,[SEED],movie.TOTAL)
        targets,_,_ = h._trace(folder,arrays,cfg["start"])
    assert cfg["job"] == SCHEDULE[variant] and targets[0] == scored["targets"]
    assert scored["variant"] == variant and scored["seed"] == SEED and scored["frames"] == movie.TOTAL
    data = {k:v[:,0] for k,v in arrays.items()}
    arm,obj,names = data["arm"],data["objects"],cfg["objects"]
    home = np.array(cfg["home"][0])
    phys = h._physical(arm,obj,names,home)
    assert bool(data["success"].any()) == scored["native"]
    for k in ("home","picked","placed","intervals","passed","event","overlap_steps"):
        assert phys[k] == scored["physical"][k]
    request = data["request"]
    projected = compare(request.astype(np.float32) if variant=="C" else request,data["commands"])
    assert projected["after"] == 0. and projected["scalars"] == 7980
    if variant == "R12":
        assert scored["projection"]["after"] == 0. and scored["projection"]["scalars"] == 7980
        assert max(scored["replay_max_abs"].values()) < 1.e-6
    coverage = h._coverage(request[20:],data["commands"][20:],arm[20:])
    for k,v in coverage.items():
        np.testing.assert_allclose(v,scored["coverage"][k],atol=1.e-5,rtol=0.)
    policy = (rule_audit(z,prefix,data,home,rows) if variant=="C" else network_audit(z,prefix,data,scored))
    motion = phys["movement"]["red"]
    comparison = response(data,baseline(base,variant,names),names,motion["close_step"])
    if comparison["close"]:
        np.testing.assert_allclose(comparison["close"]["error_xy_mm"],motion["close_xy_mm"],atol=1.e-5)
    event = json.loads((folder/"shift.json").read_bytes())
    shift = displacement(event,obj,names)
    reference = scored["disturbance"]
    assert shift["post_step_within_tolerance"] == reference["post_step_within_tolerance"]
    assert shift["post_step_tolerance_mm"] == reference["post_step_tolerance_mm"] == .2
    np.testing.assert_array_equal(shift["requested_mm"],reference["command_mm"])
    assert comparison["first_red_pick"] == reference["first_red_pick"]
    np.testing.assert_allclose(shift["observed_xyz_mm"],reference["jump_mm"],rtol=0.,atol=1.e-5)
    for k in ("original_layout_gap_mm","reach_before_mm","tcp_change_at_80_mm"):
        np.testing.assert_allclose(comparison[k],reference[k],rtol=0.,atol=1.e-4)
    summary = dict(variant=variant,event=phys["event"],home=phys["home"],native=scored["native"],
                   pieces=prev.pieces(arm,obj,names,phys),red=motion,policy=policy,
                   shift=shift,response=comparison,coverage=coverage,
                   dispatch=rows[4]["meta"]["dispatch"],front_detection_xy_mm=visible(z,prefix),
                   projection=projected,baseline=BASELINES[variant])
    initial = dict(arm=arm[19],objects=dict(zip(names,obj[19],strict=True)))
    return summary, initial


def reconcile(out,schedule,local,server):
    out.mkdir(exist_ok=True)
    (out/"schedule.json").write_bytes(schedule)
    shards,ids,results = {},[],[]
    for v in video.JOBS:
        (out/v).mkdir(exist_ok=True)
        key = f"{SEED}_{v}"
        ids.append(key)
        row = dict(id=key,run_id=KEY,input_sha256=digest(schedule),status="ok")
        path = v+"/physical.jsonl"
        (out/path).write_text(encode(dict(row,score=int(local[v])))+"\n",encoding="utf8")
        shards[path] = digest((out/path).read_bytes())
        results.append(encode(dict(row,score=int(server[v]))))
    (out/"results.jsonl").write_text("\n".join(results)+"\n",encoding="utf8")
    (out/"shards.json").write_text(encode(dict(shards=shards)),encoding="utf8")
    check(out,"research-replay","research_check",dict(experiment=dict(
        run_id=KEY,input="schedule.json",input_sha256=digest(schedule),expected_ids=ids,
        shards="shards.json",results="results.jsonl",min_score=0,max_score=1)))


def checker_inputs(z,out,summary,scores):
    schedule = z.read("attempts/fit/1/out/schedule.json")
    (out/"events.json").write_bytes(z.read("events.json"))
    audit = out/"audit"
    audit.mkdir(exist_ok=True)
    for name in ("plan.json","state.json","events.json"):
        (audit/name).write_bytes(z.read("audit/"+name))
    (audit/"failed_receipt.json").write_bytes(z.read(FAILED+"receipt.json"))
    (audit/"failed_log.txt").write_bytes(z.read(FAILED+"log.txt"))
    reconcile(out,schedule,{k:summary[k]["event"] for k in video.JOBS},
              {k:scores[k]["physical"]["event"] for k in video.JOBS})
    reconcile(out/"pickup",schedule,{k:summary[k]["response"]["first_red_pick"] is not None for k in video.JOBS},
              {k:scores[k]["disturbance"]["first_red_pick"] is not None for k in video.JOBS})
    check(out,"workflow-recheck","ops_check",dict(progress=dict(
        run_id=AUDIT,expected_version=digest(z.read("audit/plan.json")),events="audit/events.json",expected_total=1,
        require_done=True,max_idle_s=3600,max_age_s=86400)))


def films(z,base,out):
    qa = json.loads((base/video.QA).read_bytes())
    assert qa["frames"] == movie.TOTAL and qa["fps"] == movie.FPS and qa["pts_verified"]
    for k,v in video.metadata(z).items():
        assert qa[k] == v
    paths = [base/name for name in (video.PAIR,*video.CLIPS.values())]
    for path in paths:
        assert digest(path.read_bytes()) == qa["sha256"][path.name]
    sources = [video.frames(z,v) for v in video.JOBS]
    views = [video.decoded(p,video.canvas_size() if p==paths[0] else movie.SIZE) for p in paths]
    roots = {v:video.source(z,v)[0] for v in video.JOBS}
    for sub in ("compare","C/front","R12/front"):
        (out/sub).mkdir(exist_ok=True)
    samples = []
    w,_ = movie.SIZE
    for t,(a,b,screen,c,r) in enumerate(zip(*sources,*views,strict=True),1):
        for label,src,decoded in (("left",a,screen[video.TOP:-video.BOTTOM,:w]),
                                  ("right",b,screen[video.TOP:-video.BOTTOM,w+video.GAP:]),
                                  ("C",a,c),("R12",b,r)):
            error = movie.mae(src,decoded)
            assert error < 5. and abs(error-qa["per_step_mae"][label][t-1]) < 1.e-9,(label,t)
        for v,prefix in roots.items():
            name = v+"/"+frame_name(t)
            (out/name).write_bytes(z.read(prefix+frame_name(t)))
            if t in SAMPLES:
                samples.append(dict(path=name,width=movie.SIZE[0],height=movie.SIZE[1]))
        if t in SAMPLES:
            dst = f"compare/{t:04d}.jpg"
            ok,raw = cv2.imencode(".jpg",screen,[cv2.IMWRITE_JPEG_QUALITY,95])
            assert ok
            (out/dst).write_bytes(raw.tobytes())
            width,height = video.canvas_size()
            samples.append(dict(path=dst,width=width,height=height))
    assert t == movie.TOTAL and len(samples) == 3*len(SAMPLES)
    check(out,"deliverable-check","media_check",dict(images=samples))
    return dict(frames=t,checks=4*t,sha256=qa["sha256"],max_mae=qa["max_mae"],sampled_steps=SAMPLES)


def review(base,physics_only=False):
    cv2.setNumThreads(1)
    out = base/KEY
    out.mkdir(exist_ok=True)
    with ZipFile(base/video.ARCHIVE) as z:
        stages, summary = archive(z)
        start = {}
        for v in video.JOBS:
            summary[v],start[v] = inspect(z,base,out/v,v,stages["verify"][v])
            summary[v]["seconds"] = stages[v.lower()]["gpu_seconds"]
        summary["initial"] = prev.start_delta(start["C"],start["R12"])
        np.testing.assert_array_equal(summary["C"]["shift"]["observed_xyz_mm"],
                                      summary["R12"]["shift"]["observed_xyz_mm"])
        summary["verification"]["post_step_within_tolerance"] = {
            v:summary[v]["shift"]["post_step_within_tolerance"] for v in video.JOBS}
        checker_inputs(z,out,summary,stages["verify"])
        (out/"physics.json").write_text(encode(summary),encoding="utf8")
        if not physics_only:
            summary["video"] = films(z,base,out)
            (out/"review.json").write_text(encode(summary),encoding="utf8")
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    parser = ArgumentParser()
    parser.add_argument("--physics-only",action="store_true")
    result = review(movie.BASE,parser.parse_args().physics_only)
    print(encode({v:dict(event=result[v]["event"],red=result[v]["red"],
                         shift=result[v]["shift"],close=result[v]["response"]["close"],
                         pickup=result[v]["response"]["red_window_pickup_15"]) for v in video.JOBS}))
