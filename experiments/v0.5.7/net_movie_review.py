"""Offline checks for one R12 take (failed verification, CPU repair) and archived C.

Run python -B -m experiments net_movie_review.py after hl_compare_video.py.
All step numbers are one-based, including the 20-step warmup. No actor is run.
"""
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import hl_compare_video as video
import hl_movie as movie
import hl_record
import hl_score as score
import net_record as net
from hl_review import CODE, check, digest, encode


GREEN_VIEW = 470  # Post-hoc illustration during descent. Never used by the scorer.
SAMPLES = (1, 20, 100, 150, 200, 280, 340, 425, GREEN_VIEW, 480, 540, 590)
REPAIR = "v057_net_verify"
FAILED = "attempts/verify/1/"


def first_run(mask, length, start):
    """First step of a full qualifying sequence. start is a zero-based index."""
    if start is None or start+length > len(mask):
        return None
    hits = np.flatnonzero(np.convolve(mask[start:], np.ones(length, int), "valid") == length)
    return int(start + hits[0] + 1) if len(hits) else None


def when(step):
    return None if step is None else dict(step=step, seconds=step/movie.FPS)


def pieces(arm, obj, names, phys):
    """Report contact proxies independently of nominal phases. Preserve failed attempts."""
    report = {}
    for j, c in enumerate(score.COLORS):
        hand = arm[:, :7] if j == 1 else arm[:, 7:]
        block = obj[:, names.index(c+"_brick")]
        paper = obj[:, names.index(score.PAPERS[j]+"_paper")]
        center = score._center(block)
        lift = (center[:,2]-center[19,2])*1000
        gap = np.linalg.norm((center-score._tcp(hand))*1000, axis=-1)
        held = (lift >= 20) & (gap < 40) & (hand[:,6] < 3.2)
        pickup = first_run(held, 15, score.WARM)
        assert bool(pickup) == phys["picked"][c]
        after = pickup+14 if pickup else None
        opened = first_run(hand[:,6] > 4, 5, after)
        clear = (hand[:,6] > 4) & (gap >= 40)
        release = first_run(clear, 5, after)
        error = block[:,:3]-paper[:,:3]
        speed = np.linalg.norm(block[:,7:10], axis=1)
        inside = (np.abs(error) < [.08,.12,.04]).all(1) & (speed < .5)

        def stable(t):
            b = block[t:t+25,:3]
            return (inside[t:t+25] & clear[t:t+25]).all() and (
                np.linalg.norm(b[:,None]-b[None,:],axis=2).max()*1000 <= 5.)

        assert bool(stable(len(arm)-25)) == phys["placed"][c]
        put = None if not release else next(
            (i+1 for i in range(release-1, len(arm)-24) if stable(i)), None)
        report[c] = dict(
            close=when(phys["movement"][c]["close_step"]), pickup_15=when(pickup),
            transfer_steps=phys["intervals"][c], open_5=when(opened),
            released_5=when(release), first_stable_25=when(put), placed_final=phys["placed"][c],
            peak_lift_mm=float(lift[20:].max()), end_xyz_mm=(error[-1]*1000).tolist(),
            end_center_xy_distance_mm=float(np.linalg.norm(center[-1,:2]-paper[-1,:2])*1000),
            final_25_max_abs_xyz_mm=(abs(error[-25:]).max(0)*1000).tolist(),
            final_25_max_speed_m_s=float(speed[-25:].max()))
        if c == "green":
            report[c]["illustration"] = dict(**when(GREEN_VIEW), lift_mm=float(lift[GREEN_VIEW-1]),
                above_final_mm=float(lift[GREEN_VIEW-1]-lift[-1]))
    return report


def start_delta(a, b):
    """Compare measured wrist and rigid body states after the common warmup."""
    assert set(a["objects"]) == set(b["objects"])
    diff = b["arm"].reshape(2,7)-a["arm"].reshape(2,7)
    obj = {}
    for name, ref in a["objects"].items():
        actual = b["objects"][name]
        pos = (actual[:3]-ref[:3])*1000
        q,r = (x[3:7].astype(float) for x in (ref,actual))
        cosine = abs(q@r)/(np.linalg.norm(q)*np.linalg.norm(r))
        obj[name] = dict(delta_xyz_mm=pos.tolist(), distance_mm=float(np.linalg.norm(pos)),
                         angle_deg=float(np.rad2deg(2*np.arccos(np.clip(cosine,0.,1.)))))
    return dict(step=20, direction="R12 minus C", objects=obj,
                max_object_mm=max(y["distance_mm"] for y in obj.values()),
                wrist_distance_mm=(np.linalg.norm(diff[:,:3],axis=1)*1000).tolist(),
                jaw_delta=diff[:,6].tolist(), full_arm_equal=np.array_equal(a["arm"], b["arm"]),
                all_objects_equal=all(np.array_equal(x,b["objects"][n]) for n,x in a["objects"].items()))


def check_source_files(frozen):
    for name,h in frozen["files"].items():
        if name.startswith(("src/net_", "src/test_net_", "src/hl_", "src/test_hl_")):
            assert digest((CODE/Path(name).name).read_bytes()) == h, name


def offline_score(z, state, stamp):
    """The original verification must remain failed. Only the CPU run supplies scores."""
    assert state["status"] == "blocked" and "verify" not in state["accepted"]
    events = json.loads(z.read("events.json"))
    assert all(e["run_id"] == video.NET and e["version"] == stamp for e in events)
    assert events[-1]["completed"] == 4 and events[-1]["state"] == "running"
    attempts = [row for row in state["attempts"] if row["task"] == "verify"]
    assert len(attempts) == 1 and attempts[0]["path"] == FAILED[:-1]
    receipt = json.loads(z.read(FAILED+"receipt.json"))
    assert receipt["plan"] == stamp and receipt["attempt"] == attempts[0]["path"]
    assert receipt["result"] == attempts[0]["result"] == "failed"
    assert z.read(FAILED+"log.txt") and FAILED+"out/result.json" not in z.namelist()
    frozen = json.loads(z.read("repair/plan.json"))
    assert frozen["plan"]["run_id"] == REPAIR
    repaired = json.loads(z.read("repair/state.json"))
    assert repaired["run_id"] == REPAIR and repaired["status"] == "done"
    assert repaired["plan_sha256"] == digest(z.read("repair/plan.json"))
    assert repaired["events_sha256"] == digest(z.read("repair/events.json"))
    assert set(repaired["accepted"]) == {"verify"} and not any(repaired["remaining"].values())
    check_source_files(frozen)
    return video.repaired(z)


def archive(z, run):
    def read(name):
        return json.loads(z.read(name))

    item = video.metadata(z,run)
    state = read("state.json")
    plan, stamp = read("plan.json"), digest(z.read("plan.json"))
    assert state["plan_sha256"] == stamp and plan["plan"]["run_id"] == run
    assert not any(state["remaining"].values())
    if run == movie.RUN:
        assert state["status"] == "done" and digest(z.read("events.json")) == state["events_sha256"]
    assert len(set(z.namelist())) == len(z.namelist())
    check_source_files(plan)
    stages = {}
    for task in plan["plan"]["tasks"]:
        stage = task["id"]
        assert stage not in stages
        if run == video.NET and stage == "verify":
            stages[stage] = offline_score(z,state,stamp)
            continue
        record = state["accepted"][stage]
        root = record["path"]
        assert root == f"attempts/{stage}/1"
        receipt = read(root+"/receipt.json")
        assert receipt["plan"] == stamp and receipt["result"] == "accepted"
        assert receipt["hashes"] == record["hashes"] and set(record["hashes"]) == set(task["outputs"])
        for name,h in record["hashes"].items():
            if name != "hl_sim.log":
                assert digest(z.read(root+"/out/"+name)) == h, name
        value = read(root+"/out/result.json")
        assert value["stage"] == stage and value["plan"] == stamp
        stages[stage] = value["result"]
    assert set(stages) == {"unit", "pilot", "fit", "evaluate", "verify"}
    assert set(state["accepted"]) == (set(stages)-{"verify"} if run == video.NET else set(stages))
    cfg = read(movie.PREFIX+"config.json")
    expected = hl_record.JOB if run == movie.RUN else net.JOB
    assert cfg["job"] == expected == read("attempts/fit/1/out/schedule.json")
    campaign = plan["plan"]["campaign"]
    assert campaign["job"] == expected
    if run == video.NET:
        for name, fingerprint in stages["fit"]["weights"].items():
            assert plan["files"][name] == fingerprint
        assert stages["fit"]["weights"]["weights/v056_fit112/R12_3072.pt"] == net.JOB["weights"]
        assert net.DINO in stages["fit"]["weights"]
    assert not stages["fit"]["training"] and stages["evaluate"]["episodes"] == 1
    elapsed = stages["evaluate"]["gpu_seconds"]
    assert 0 < elapsed <= plan["plan"]["budget"]["gpu_seconds"]
    assert campaign["previous_gpu_seconds"] + elapsed <= 3600
    assert campaign["previous_episodes"] + 1 <= 80
    return item, cfg, stamp, elapsed, stages["verify"]


def checker_inputs(z, out, run, stamp, computed, recorded):
    schedule = z.read("attempts/fit/1/out/schedule.json")
    (out/"schedule.json").write_bytes(schedule)
    (out/"events.json").write_bytes(z.read("events.json"))
    key = str(hl_record.SEED)
    meta = dict(id=key,run_id=run,input_sha256=digest(schedule),status="ok")
    for filename, flag in (("physical.jsonl",computed), ("results.jsonl",recorded)):
        (out/filename).write_text(encode(dict(meta,score=int(flag)))+"\n",encoding="utf8")
    shards = {"physical.jsonl":digest((out/"physical.jsonl").read_bytes())}
    (out/"shards.json").write_text(encode(dict(shards=shards)),encoding="utf8")
    check(out,"research-replay","research_check",dict(experiment=dict(
        run_id=run,input="schedule.json",input_sha256=digest(schedule),expected_ids=[key],
        shards="shards.json",results="results.jsonl",min_score=0,max_score=1)))
    # The original capture is blocked at four nodes. Only the CPU repair completed.
    if run == video.NET:
        repair = out/"repair"
        repair.mkdir(exist_ok=True)
        for name in ("plan.json","state.json","events.json"):
            (repair/name).write_bytes(z.read("repair/"+name))
        (repair/"failed_receipt.json").write_bytes(z.read(FAILED+"receipt.json"))
        (repair/"failed_log.txt").write_bytes(z.read(FAILED+"log.txt"))
        assert json.loads((repair/"failed_receipt.json").read_bytes())["plan"] == stamp
        check(out,"workflow-recheck","ops_check",dict(progress=dict(
            run_id=REPAIR,expected_version=digest(z.read("repair/plan.json")),
            events="repair/events.json",expected_total=1,
            require_done=True,max_idle_s=3600,max_age_s=86400)))


def network_audit(z, arm, issued, request):
    import sensor65
    import vision100

    with np.load(BytesIO(z.read(movie.PREFIX+"network.npz")),allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    assert set(data) == {*net.FIELDS, "raw", "affine"}
    assert all(len(v) == 114 and np.isfinite(v).all() for v in data.values())
    assert data["raw"].shape == data["affine"].shape == (114,5,14)
    assert data["views"].shape == (114,3,384)
    previous = [x[15:-5].reshape(114,5,14) for x in (arm,issued)]
    robot, prev = sensor65.measurements(*previous)
    np.testing.assert_allclose(robot,data["robot"],atol=1.e-6,rtol=0.)
    np.testing.assert_allclose(prev,data["prev"],atol=1.e-6,rtol=0.)
    decoded = sensor65.wrist(data["raw"]).reshape(-1,14)
    np.testing.assert_allclose(decoded,request[20:],atol=1.e-7,rtol=0.)
    vision = vision100.Vision(net.JOB["fallback"])
    shapes = set()
    for q in range(118):
        front = None
        if q in vision100.TICKS:
            raw = z.read(movie.PREFIX+hl_record.frame_name(q*5))
            front = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
        value = vision.step(q,front)
        if q < 4:
            continue
        for k,x in zip(("ids","skills","goals"),value,strict=True):
            np.testing.assert_allclose(data[k][q-4],x,rtol=0.,atol=1.e-6)
        for side in (1,2):
            img = z.read(movie.PREFIX+net.wrist_name(q,side))
            wrist = cv2.imdecode(np.frombuffer(img,np.uint8),cv2.IMREAD_COLOR)
            assert wrist is not None and wrist.shape[-1] == 3
            shapes.add(wrist.shape)
    logged = json.loads(z.read(movie.PREFIX+"vision100.json"))
    assert vision.decisions == logged["decisions"]
    residual = (data["raw"]-data["affine"]).reshape(-1,2,7)
    return dict(packets=114, wrist_frames=228, wrist_shapes=sorted(shapes), decisions=vision.decisions,
                targets=list(map(bool,vision.targets)), weights=net.JOB["weights"],
                mean_tcp_residual_mm=float(np.linalg.norm(residual[...,:3],axis=-1).mean()*1000),
                max_request_error=float(abs(decoded-request[20:]).max()), model_replayed_locally=False)


def inspect(z, out, run):
    item, cfg, stamp, elapsed, scored = archive(z,run)
    out.mkdir(exist_ok=True)
    assert item["seed"] == scored["seed"] == hl_record.SEED
    assert item["variant"] == scored["variant"] and scored["frames"] == movie.TOTAL
    data = {}
    for file in ("state.npz","tx62.npz"):
        with np.load(BytesIO(z.read(movie.PREFIX+file)),allow_pickle=False) as raw:
            for k in raw.files:
                v = raw[k]
                assert k not in data and v.shape[:2] == (movie.TOTAL,1) and np.isfinite(v).all()
                data[k] = v
    assert not data["done"].any() and np.isin(data["success"],[0,1]).all()
    assert bool(data["success"].any()) == scored["native"]
    np.testing.assert_array_equal(data["command_sent"],data["commands"])
    (out/"trace.jsonl").write_bytes(z.read(movie.PREFIX+"trace.jsonl"))
    with patch.object(score,"N",1):
        score._native(data["native_action"],data["command_sent"],data["links"][:,:,0])
        if run == video.NET:
            from net_verify import runtime_projection
            with runtime_projection():
                targets, _, _ = score._trace(out,data,cfg["start"])
        else:
            targets, _, _ = score._trace(out,data,cfg["start"])
    assert scored["targets"] == targets[0]
    arm, obj, request, issued = (data[k][:,0] for k in ("arm","objects","request","commands"))
    names = cfg["objects"]
    phys = score._physical(arm,obj,names,np.array(cfg["home"][0]))
    for key in ("home","passed","event","overlap_steps","placed","intervals","picked"):
        assert phys[key] == scored["physical"][key], key
    coverage = score._coverage(request[20:],issued[20:],arm[20:])
    for k,v in coverage.items():
        np.testing.assert_allclose(v,scored["coverage"][k],atol=1.e-5,rtol=0.)
    result = dict(item,plan=stamp,seconds=elapsed,coverage=coverage,event=phys["event"],
                  native=scored["native"],home=phys["home"],pieces=pieces(arm,obj,names,phys))
    if run == video.NET:
        from net_verify import compare
        projection = compare(request,issued)
        assert projection["scalars"] == scored["projection"]["scalars"]
        assert projection["after"] == scored["projection"]["after"] == 0.
        result["verification"] = dict(
            original_status="blocked", original_verify="failed", original_accepted=4,
            failed_receipt_sha256=digest(z.read(FAILED+"receipt.json")),
            failed_log_sha256=digest(z.read(FAILED+"log.txt")),
            repair_id=REPAIR, repair_plan=digest(z.read("repair/plan.json")),
            repair_status="done", repair_accepted=1, projection=projection)
        network = network_audit(z,arm,issued,request)
        for k in ("targets","packets","decisions"):
            assert network[k] == scored[k]
        np.testing.assert_allclose(network["mean_tcp_residual_mm"],scored["mean_tcp_residual_mm"],
                                   atol=1.e-5,rtol=0.)
        result["network"] = dict(**network,server_replay_max_abs=scored["replay_max_abs"])
    checker_inputs(z,out,run,stamp,phys["event"],scored["physical"]["event"])
    initial = dict(arm=arm[19],objects=dict(zip(names,obj[19],strict=True)))
    return result, initial, scored


def films(base, out, left, right):
    """Re-check the delivered bytes, not just the encoder's success status."""
    qa = json.loads((base/"V057_compare.json").read_bytes())
    assert qa["frames"] == movie.TOTAL and qa["fps"] == movie.FPS and qa["pts_verified"]
    assert qa["left"] == video.metadata(left,movie.RUN) and qa["right"] == video.metadata(right,video.NET)
    pair, single = base/"V057_compare.mp4", base/"V057_network.mp4"
    for path in (pair,single):
        assert digest(path.read_bytes()) == qa["sha256"][path.name]
    frames = zip(movie.frames(left),video.network_frames(right),video.decoded(pair,video.canvas_size()),
                 video.decoded(single,movie.SIZE),strict=True)
    (out/"front").mkdir(exist_ok=True)
    (out/"compare").mkdir(exist_ok=True)
    samples = []
    w,_ = movie.SIZE
    for step,(a,b,screen,net_view) in enumerate(frames,1):
        for label,src,decoded in (("left",a,screen[video.TOP:-video.BOTTOM,:w]),
                                  ("right",b,screen[video.TOP:-video.BOTTOM,w+video.GAP:]),
                                  ("network",b,net_view)):
            error = movie.mae(src,decoded)
            assert error < 5 and abs(error-qa["per_step_mae"][label][step-1]) < 1.e-9, (label,step)
        name = hl_record.frame_name(step)
        (out/name).write_bytes(right.read(movie.PREFIX+name))
        if step in SAMPLES:
            dst = f"compare/{step:04d}.jpg"
            ok, jpeg = cv2.imencode(".jpg",screen,[cv2.IMWRITE_JPEG_QUALITY,95])
            assert ok
            (out/dst).write_bytes(jpeg.tobytes())
            for path,(width,height) in ((name,movie.SIZE),(dst,video.canvas_size())):
                samples.append(dict(path=path,width=width,height=height))
    assert step == movie.TOTAL and len(samples) == 2*len(SAMPLES)
    check(out,"deliverable-check","media_check",dict(images=samples))
    return dict(frames=step,checks=3*step,sampled_steps=SAMPLES,sha256=qa["sha256"],max_mae=qa["max_mae"])


def review(base):
    out = base/video.NET
    out.mkdir(exist_ok=True)
    with ZipFile(base/(movie.RUN+".zip")) as left, ZipFile(base/video.RIGHT_ARCHIVE) as right:
        a, x, _ = inspect(left,out/"left",movie.RUN)
        b, y, server = inspect(right,out,video.NET)
        frozen = json.loads(right.read("plan.json"))
        campaign = frozen["plan"]["campaign"]
        assert campaign["history"]["left"] == a["plan"]
        for path in ("state.json","plan.json",movie.PREFIX+"state.npz",movie.PREFIX+"config.json"):
            assert frozen["files"]["runs/research/"+movie.RUN+"/"+path] == digest(left.read(path))
        delta = start_delta(x,y)
        for k, v in (("arm",max(delta["wrist_distance_mm"])), ("objects",delta["max_object_mm"])):
            np.testing.assert_allclose(v,server["initial_mm"][k],atol=1.e-5,rtol=1.e-6)
        summary = dict(left=a,right=b,initial=delta,video=films(base,out,left,right),
                       cumulative_gpu_seconds=campaign["previous_gpu_seconds"]+b["seconds"],
                       cumulative_episodes=campaign["previous_episodes"]+1)
    (out/"review.json").write_text(encode(summary),encoding="utf8")
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    print(encode(review(movie.BASE)))
