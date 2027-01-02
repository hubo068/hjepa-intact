"""Export and verify the original C and five-frame controller from their sealed recordings.

Run python -B -m experiments follow_video.py after fetching v057_follow.zip.
"""
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from hl_review import check
import shift_video as video
import shift50_overlay as overlay
from shift50_record import EVENT
from shift50_review import SAMPLES
from shift50_video import footer
from shift_video import TOP, BOTTOM, GAP, canvas_size, decoded, font, frames, h, require, source, verified


RUN, STEP = "v057_follow", EVENT["step"]
ARCHIVE = RUN+".zip"
PAIR, QA, PLAYER = "V057_follow.mp4", "V057_follow.json", "play_follow.html"
CLIPS = {"C":"V057_follow_C.mp4","new":"V057_follow_new.mp4"}
TITLES = ("原版 C","新版 C · 每 5 帧复查")
NOTES = ("第 35 帧复查红块","对准后闭爪")


def manifest(z):
    require(len(z.namelist()) == len(set(z.namelist())), "Repeated archive member")
    plan = z.read("plan.json")
    stamp = sha256(plan).hexdigest()
    state = json.loads(z.read("state.json"))
    require(state["run_id"] == json.loads(plan)["plan"]["run_id"] == RUN and
            state["status"] == "done" and state["plan_sha256"] == stamp and
            state["events_sha256"] == sha256(z.read("events.json")).hexdigest(), "Unsealed run "+RUN)
    require({"baseline","follow","verify"} <= set(state["accepted"]), "Missing paired recordings")
    for key in ("baseline","follow","verify"):
        folder = f"attempts/{key}/1"
        record = state["accepted"][key]
        receipt = json.loads(z.read(folder+"/receipt.json"))
        require(record["path"] == receipt["attempt"] == folder and
                receipt["result"] == "accepted" and receipt["plan"] == stamp and
                receipt["hashes"] == record["hashes"], "Wrong receipt "+key)
        if key == "verify":
            audit = json.loads(verified(z,folder+"/out/",record["hashes"],"result.json"))
    require(audit["plan"] == stamp and audit["stage"] == "verify" and
            set(audit["result"]) == {"baseline","follow"}, "Paired physics receipt")
    return stamp,audit["result"]


def take(z,stage,stamp,score):
    prefix,hashes = source(z,stage)
    cfg = json.loads(verified(z,prefix,hashes,"config.json"))
    job = cfg["job"]
    require(job["variant"] == "C" and job["seeds"] == [182507980] and
            job["task"] == cfg["task"] == "sort_blocks" and job["packets"]*5 == h.TOTAL
            and job["camera"] == "camera_front" and abs(cfg["dt"]-1/h.FPS) < 1.e-7, "Policy or clock")
    rows = verified(z,prefix,hashes,"trace.jsonl").splitlines()
    require([json.loads(row)["q"] for row in rows] == list(range(job["packets"])), "Packet clock")
    meta = json.loads(rows[7])["meta"]
    if stage == "baseline":
        require(meta.get("recheck",{}).get("color") == 0 and "tracking" not in meta, "Original C recheck")
    else:
        require(meta.get("tracking",{}).get("step") == 35, "New C tracking")
    event = json.loads(verified(z,prefix,hashes,"shift.json"))
    require(all(event[k] == v for k,v in EVENT.items()),"Wrong shift")
    with np.load(BytesIO(verified(z,prefix,hashes,"state.npz")),allow_pickle=False) as data:
        arm,obj = data["arm"][:,0],data["objects"][:,0]
    require(len(arm) == len(obj) == h.TOTAL, "Trajectory count")
    block = obj[:,cfg["objects"].index("red_brick")]
    command = np.subtract(event["requested"],event["before"])
    require(np.allclose(event["before"],block[STEP-2,:7],rtol=0,atol=1.e-6)
            and np.allclose(command,EVENT["delta_m"]+[0.]*4,rtol=0,atol=1.e-7), "Wrong pose write")
    jump = (block[STEP-1,:3]-block[STEP-2,:3])*1000
    require(np.isfinite(jump).all(), "Invalid displacement")
    within = bool(np.allclose(jump,np.array(EVENT["delta_m"])*1000,rtol=0,atol=.2))
    recorded = score["disturbance"]
    require(np.allclose(recorded["jump_mm"],jump,atol=1.e-5,rtol=0.) and
            np.allclose(recorded["command_mm"],command[:3]*1000,atol=1.e-5,rtol=0.) and
            recorded["post_step_within_tolerance"] is within and recorded["post_step_tolerance_mm"] == .2,
            "Recorded disturbance "+stage)
    info = dict(run_id=RUN,stage=stage,plan_sha256=stamp,state_sha256=hashes["state.npz"],
                trace_sha256=hashes["trace.jsonl"],command_mm=(command[:3]*1000).tolist(),
                jump_mm=jump.tolist(),post_step_within_tolerance=within,post_step_tolerance_mm=.2)
    return info,overlay.track(arm,block),cfg["objects"],obj[19],arm[19]


def metadata(z):
    stamp,scores = manifest(z)
    a,b = (take(z,stage,stamp,scores[stage]) for stage in ("baseline","follow"))
    require(a[2] == b[2] and np.array_equal(a[3],b[3]) and np.array_equal(a[4],b[4]), "Initial states")
    aa,bb = (f'{item[0]["jump_mm"][1]:.2f}' for item in (a,b))
    label = f"第 {STEP} 帧移位 · 指令 {EVENT['delta_m'][1]*1000:g} mm · 步末 "
    label += (aa if aa==bb else f"原 {aa} / 新 {bb}")+" mm"
    meta = dict(run_id=RUN,seed=182507980,step=STEP,event_pts_s=(STEP-1)/h.FPS,caption=label,
                titles=list(TITLES),notes=list(NOTES),plan_sha256=stamp,
                measurements=dict(C=a[0],new=b[0]))
    return meta,[a[1],b[1]]


def player(label,tracks):
    page = overlay.page(label,tracks)
    page = page.replace("第 50 帧移位 · C 与 R12 同步对照","每 5 帧复查 · 新旧 C 对照")
    page = page.replace("左侧纯启发式 C，右侧神经策略 R12","左侧原版 C，右侧每 5 帧复查的新版 C")
    page = page.replace("V057_shift50_R12.mp4\">R12",CLIPS["new"]+"\">新版 C")
    page = page.replace("V057_shift50_C.mp4\">C",CLIPS["C"]+"\">原版 C")
    page = page.replace("V057_shift50.mp4",PAIR)
    # Fit both measured traces in the same coordinate system. Both sides
    # have the step-49 red centre at (0,0), with positive world Y to the left.
    points = np.array(tracks)[:,:,:4].reshape(-1,2)
    x,y = (points.min(axis=0)+points.max(axis=0))/2
    dx,dy = np.ptp(points,axis=0)
    scale = min(2.65,144/max(1,dx),345/max(1,dy))
    page = page.replace("u=y=>137-2.65*y,w=x=>125-2.65*x",
                        f"u=y=>212-{scale}*(y-({y})),w=x=>193-{scale}*(x-({x}))")
    page = page.replace("321,88,53,3",f"321,88,{20*scale},3")
    require("R12" not in page and "V057_shift" not in page and page.count("<video ") == 1
            and all(name in page for name in (PAIR,*CLIPS.values())), "Wrong player links")
    return page


def pair_frames(z):
    return zip(frames(z,"baseline"),frames(z,"follow"),strict=True)


def compose(z,*,strip):
    width,height = canvas_size()
    screen = np.empty((height,width,3),np.uint8)
    screen[:] = (44,28,16)
    screen[:TOP] = video.header()
    small,bold = font(31),font(33,True)
    for t,(a,b) in enumerate(pair_frames(z),1):
        screen[TOP:-BOTTOM,:h.SIZE[0]] = a
        screen[TOP:-BOTTOM,h.SIZE[0]+GAP:] = b
        screen[-BOTTOM:] = strip(t,small,bold)
        yield screen,a,b


def verify(z,paths,strip,out):
    """Decode all streams. Check both halves, both standalone films and frame timestamps."""
    views = [decoded(p,canvas_size() if i==0 else h.SIZE) for i,p in enumerate(paths)]
    errors = {k:[] for k in ("left","right","C","new")}
    changes,prior = {k:[] for k in errors},{}
    small,bold = font(31),font(33,True)
    samples = {"compare":[],"C":[],"new":[]}
    w = h.SIZE[0]
    heading = video.header().copy()
    for t,((a,b),screen,c,d) in enumerate(zip(pair_frames(z),*views,strict=True),1):
        for key,src,img in (("left",a,screen[TOP:-BOTTOM,:w]),("right",b,screen[TOP:-BOTTOM,w+GAP:]),
                            ("C",a,c),("new",b,d)):
            err = h.mae(src,img)
            require(err < 5., f"Source mismatch {key} step {t}")
            errors[key].append(err)
            if t > 1:
                changes[key].append(h.mae(prior[key],img))
            prior[key] = img
        if t in SAMPLES:
            require(h.mae(screen[:TOP],heading) < 5. and
                    h.mae(screen[-BOTTOM:],strip(t,small,bold).copy()) < 5., f"Labels at {t}")
            for key,img in (("compare",screen),("C",c),("new",d)):
                file = f"{t:04d}.jpg"
                name = file if key=="compare" else "front/"+file
                dst = out/key/name
                dst.parent.mkdir(parents=True,exist_ok=True)
                ok,data = cv2.imencode(".jpg",img)
                require(ok, "Screenshot encoding")
                dst.write_bytes(data.tobytes())
                samples[key].append(dict(path=name,width=img.shape[1],height=img.shape[0]))
    n = len(errors["left"])
    require(n == h.TOTAL and all(len(v)==len(SAMPLES) for v in samples.values()),"Frame count")
    # Each view is a separate series. Matching pre-shift images across the two
    # recordings are expected and must remain in the sample inventory.
    for key,images in samples.items():
        check(out/key,"deliverable-check","media_check",dict(images=images))
    return dict(frames=n,checks=4*n,fps=h.FPS,duration_s=n/h.FPS,pts_verified=True,
                sampled_steps=list(SAMPLES),screenshots=3*len(SAMPLES),pair_size=list(canvas_size()),
                size=list(h.SIZE),max_mae={k:max(x) for k,x in errors.items()},per_step_mae=errors,
                changes={k:h.changes(x) for k,x in changes.items()},
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in paths})


def export(base):
    cv2.setNumThreads(1)
    paths = [base/name for name in (PAIR,*CLIPS.values())]
    receipt = base/QA
    with ZipFile(base/ARCHIVE) as z, TemporaryDirectory(dir=base) as temp:
        meta,tracks = metadata(z)
        page = player(meta["caption"],tracks)
        strip = partial(footer,label=meta["caption"])
        count = sum(p.exists() for p in paths)
        require(count in (0,3),"Partial video export")
        candidates = paths if count else [Path(temp)/p.name for p in paths]
        with patch.multiple(video,TITLES=TITLES,NOTES=NOTES,compose=partial(compose,strip=strip)):
            if not count:
                video.encode(z,candidates)
            evidence = verify(z,candidates,strip,base/RUN)
        result = dict(meta,**evidence,player_sha256=sha256(page.encode()).hexdigest())
        if receipt.exists():
            require(json.loads(receipt.read_bytes())==result,"Movie receipt mismatch")
        if not count:
            for src,dst in zip(candidates,paths,strict=True):
                src.rename(dst)
        if not receipt.exists():
            with receipt.open("x",encoding="utf8") as f:
                json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    (base/PLAYER).write_bytes(page.encode())
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    print(json.dumps({k:v for k,v in export(h.BASE).items() if k!="per_step_mae"}))
