"""Export two unaltered front views and a synchronized, annotated side-by-side movie.

From the project root run python -B -m experiments shift_video.py after fetching
v057_shift_audit.zip. Requires the same video dependencies and fonts as hl_compare_video.
"""
from contextlib import ExitStack
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

import hl_movie as h
from hl_movie import require
from hl_compare_video import ACCENTS, BG, LIGHT, NOTES, TITLES, add_stream, decoded, font
from hl_record import JOB as C
from net_record import JOB as R12


RUN, STEP = "v057_shift", 26
ARCHIVE = RUN+"_audit.zip"
AUDIT_SHA = "6e31e088872825c84cd7c5eab0a58abb63871263fb6c9661773cead168e78dfe"
JOBS = {"C": C, "R12": R12}
PAIR, QA = "V057_shift.mp4", "V057_shift.json"
CLIPS = {v:"V057_shift_"+v+".mp4" for v in JOBS}
TOP, BOTTOM, GAP = 88, 88, 16
CORAL = "#FF937C"


def source(z, variant):
    stage = variant.lower()
    record = json.loads(z.read("state.json"))["accepted"][stage]
    require(record["path"] == f"attempts/{stage}/1", "Wrong recording attempt")
    return record["path"]+"/out/", record["hashes"]


def verified(z, prefix, hashes, name):
    data = z.read(prefix+name)
    require(sha256(data).hexdigest() == hashes[name], "Digest mismatch "+prefix+name)
    return data


def audit(z):
    """Bind the diagnostic to the unchanged original failure and both takes."""
    require("audit/plan.json" in z.namelist(), "Unsealed audit")

    def read(key):
        return json.loads(z.read(key))

    def digest(key):
        return sha256(z.read(key)).hexdigest()

    root, state = read("state.json"), read("audit/state.json")
    frozen = read("audit/plan.json")
    plan = frozen["plan"]
    require(state["plan_sha256"] == digest("audit/plan.json") == AUDIT_SHA and
            state["run_id"] == plan["run_id"] == RUN+"_audit" and state["status"] == "done"
            and state["events_sha256"] == digest("audit/events.json") and plan["budget"] == {"cpu":1}
            and state["remaining"] == {"cpu":0}, "CPU audit")
    require(root["status"] == "blocked" and root["run_id"] == plan["campaign"]["parent"] == RUN
            and root["plan_sha256"] == digest("plan.json") == plan["campaign"]["parent_plan"]
            and set(root["accepted"]) == {"unit","pilot","fit","c","r12"}, "Recording ledger")
    folder = "attempts/verify/1/"
    require(read(folder+"receipt.json")["result"] == "failed" and
            b"assert_allclose(jump," in z.read(folder+"log.txt"), "Original tolerance verdict")
    for key in z.namelist():
        if not key.startswith("audit/"):
            require(frozen["files"]["runs/research/"+RUN+"/"+key] == digest(key), "Source "+key)
    record = state["accepted"]["verify"]
    receipt = read("audit/"+folder+"receipt.json")
    output = "audit/"+folder+"out/result.json"
    data = read(output)
    require(receipt["plan"] == data["plan"] == AUDIT_SHA and receipt["result"] == "accepted"
            and data["stage"] == "verify" and receipt["attempt"] == record["path"] == folder[:-1]
            and record["hashes"] == receipt["hashes"] == {"result.json":digest(output)}, "CPU receipt")
    a,b = [data["result"][v]["disturbance"] for v in JOBS]
    require(a["jump_mm"] == b["jump_mm"] and all(
        d["post_step_within_tolerance"] is False and d["post_step_tolerance_mm"] == .2 for d in (a,b)),
        "Post-step verdict")
    return data["result"]


def metadata(z):
    require(len(z.namelist()) == len(set(z.namelist())), "Duplicate archive member")
    state = json.loads(z.read("state.json"))
    plan = z.read("plan.json")
    require(state["run_id"] == json.loads(plan)["plan"]["run_id"] == RUN
            and state["plan_sha256"] == sha256(plan).hexdigest(), "Unsealed run")
    details = {}
    if state["status"] == "blocked":
        measured = audit(z)["C"]["disturbance"]
        details = dict(original_status="blocked", audit_sha256=AUDIT_SHA, **{
            key:measured[key] for key in ("jump_mm","post_step_within_tolerance","post_step_tolerance_mm")})
    else:
        require(state["status"] == "done" and set(state["accepted"]) ==
                {"unit","pilot","fit","c","r12","verify"}, "Unsealed run")
    for variant, job in JOBS.items():
        prefix, hashes = source(z,variant)
        cfg = json.loads(verified(z,prefix,hashes,"config.json"))
        require(cfg["job"] == job and cfg["task"] == "sort_blocks" and job["variant"] == variant
                and job["camera"] == "camera_front" and job["seeds"] == C["seeds"]
                and job["packets"]*5 == h.TOTAL and abs(cfg["dt"]-1/h.FPS) < 1.e-7,
                "Wrong policy, layout or clock "+variant)
        event = json.loads(verified(z,prefix,hashes,"shift.json"))
        require(event["step"] == STEP and event["name"] == "red_brick"
                and event["delta_m"] == [0.,.03,0.], "Wrong displacement "+variant)
    return dict(run_id=RUN,seed=C["seeds"][0],step=STEP,plan_sha256=state["plan_sha256"],
                delta_m=[0.,.03,0.],event_pts_s=(STEP-1)/h.FPS,**details)


def frames(z, variant):
    prefix, hashes = source(z, variant)
    names = [f"front/{i:04d}.jpg" for i in range(1,h.TOTAL+1)]
    require(sorted(k for k in hashes if k.startswith("front/")) == names, "Frame manifest "+variant)
    require(sorted(k for k in z.namelist() if k.startswith(prefix+"front/")) ==
            [prefix+k for k in names], "Frame inventory "+variant)
    for name in names:
        data = verified(z,prefix,hashes,name)
        bgr = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        require(bgr is not None and bgr.shape == (*h.SIZE[::-1],3), "Frame shape "+variant+" "+name)
        yield bgr


def canvas_size():
    return 2*h.SIZE[0]+GAP, h.SIZE[1]+TOP+BOTTOM


def header():
    image = Image.new("RGB",(canvas_size()[0],TOP),BG)
    draw = ImageDraw.Draw(image)
    w = h.SIZE[0]
    title, note = font(42,True),font(29)
    for i,name in enumerate(TITLES):
        x = i*(w+GAP)
        require(draw.textlength(name,title)+draw.textlength(NOTES[i],note) < w-130, "Title overflow")
        draw.rounded_rectangle((x+28,22,x+37,TOP-22),4,fill=ACCENTS[i])
        draw.text((x+60,TOP//2),name,LIGHT,title,anchor="lm")
        draw.text((x+w-30,TOP//2),NOTES[i],ACCENTS[i],note,anchor="rm")
    return np.asarray(image)[:,:,::-1]


def footer(step, small, bold, measured=None):
    """Show the injection boundary. The recorded image may lag the simulation."""
    width = canvas_size()[0]
    image = Image.new("RGB",(width,BOTTOM),BG)
    draw = ImageDraw.Draw(image)
    x = round((width-1)*step/h.TOTAL)
    tick = round((width-1)*STEP/h.TOTAL)
    draw.rectangle((0,0,width,7),fill="#425370")
    draw.rectangle((0,0,x,7),fill=ACCENTS[0])
    draw.polygon([(tick-12,0),(tick+12,0),(tick,18)],fill=CORAL)
    draw.text((28,48),f"仿真步   {step:03d} / {h.TOTAL}",LIGHT,small,anchor="lm")
    draw.text((width-28,48),f"{step/h.FPS:.2f} 秒    ·    {h.FPS} 帧/秒",LIGHT,small,anchor="rm")
    caption = f"第 {STEP} 步前   ·   红块左移指令 30 mm"
    if measured is not None:
        caption += f"   ·   步末实测 {measured:.2f} mm"
    if step < STEP:
        status = f"扰动前   {STEP-step} 帧"
    elif step == STEP:
        status = "施加扰动"
    else:
        status = f"扰动后   {step-STEP} 帧"
    mid = width//2
    draw.text((mid+80,48),caption,LIGHT,bold,anchor="rm")
    draw.rounded_rectangle((mid+110,20,mid+455,76),12,fill=CORAL if step==STEP else "#392937")
    draw.text((mid+282,48),status,BG if step==STEP else CORAL,bold,anchor="mm")
    return np.asarray(image)[:,:,::-1]


def compose(z):
    measured = metadata(z).get("jump_mm",[None,None])[1]
    width, height = canvas_size()
    w = h.SIZE[0]
    canvas = np.empty((height,width,3),np.uint8)
    canvas[:] = (44,28,16)
    canvas[:TOP] = header()
    small,bold = font(31),font(33,True)
    for step,(a,b) in enumerate(zip(frames(z,"C"),frames(z,"R12"),strict=True),1):
        canvas[TOP:-BOTTOM,:w] = a
        canvas[TOP:-BOTTOM,w+GAP:] = b
        canvas[-BOTTOM:] = footer(step,small,bold,measured)
        yield canvas,a,b


def encode(z, paths):
    # A 1000 Hz movie timebase can round the edit list on clips with B frames.
    options = {"movflags":"+faststart","movie_timescale":str(512*h.FPS)}
    with ExitStack() as stack:
        streams = []
        for path,size in zip(paths,(canvas_size(),h.SIZE,h.SIZE),strict=True):
            out = stack.enter_context(av.open(str(path),"w",format="mp4",options=options))
            streams.append((out,add_stream(out,size)))
        for i,images in enumerate(compose(z)):
            for (out,stream),img in zip(streams,images,strict=True):
                frame = av.VideoFrame.from_ndarray(img,format="bgr24")
                frame.pts,frame.time_base = i,Fraction(1,h.FPS)
                out.mux(stream.encode(frame))
        for out,stream in streams:
            out.mux(stream.encode())


def verify(z, paths):
    pair, c, r12 = paths
    source_frames = (frames(z,"C"),frames(z,"R12"))
    decoded_frames = (decoded(pair,canvas_size()),decoded(c,h.SIZE),decoded(r12,h.SIZE))
    errors = {k:[] for k in ("left","right","C","R12")}
    changes = {k:[] for k in errors}
    w = h.SIZE[0]
    prior = {}
    small,bold = font(31),font(33,True)
    for i,(a,b,screen,u,v) in enumerate(zip(*source_frames,*decoded_frames,strict=True),1):
        for k,source_img,img in (("left",a,screen[TOP:-BOTTOM,:w]),
                                 ("right",b,screen[TOP:-BOTTOM,w+GAP:]),("C",a,u),("R12",b,v)):
            err = h.mae(source_img,img)
            require(err < 5, f"Wrong frame {k} at step {i}")
            errors[k].append(err)
            if i > 1:
                changes[k].append(h.mae(prior[k],img))
            prior[k] = img
        if abs(i-STEP) <= 1:
            expected = footer(i,small,bold)
            mid = canvas_size()[0]//2
            marker = np.s_[20:76,mid+110:mid+455]
            require(h.mae(screen[-BOTTOM:][marker],expected[marker].copy()) < 8,"Displacement marker")
    require(len(errors["left"]) == h.TOTAL, "Missing frames")
    return dict(frames=h.TOTAL,fps=h.FPS,duration_s=h.TOTAL/h.FPS,pts_verified=True,
                pair_size=list(canvas_size()),size=list(h.SIZE),per_step_mae=errors,
                max_mae={k:max(x) for k,x in errors.items()},
                changes={k:h.changes(x) for k,x in changes.items()},
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in paths})


PLAYER = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>红块平移 3 厘米 · C 与 R12 同步对照</title>
<style>
*{box-sizing:border-box}
body{margin:0;height:100dvh;display:grid;grid-template-rows:minmax(0,1fr) auto;
background:#101c2c;color:#f5f9ff;font:16px "Microsoft YaHei",sans-serif}
section{position:relative;container-type:size;background:#090f17}
video{display:block;width:100%;height:100%;object-fit:contain}
canvas{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
width:min(100cqw,287.5cqh);height:auto;pointer-events:none}
footer,div{display:flex;align-items:center;justify-content:space-between;gap:.65rem;flex-wrap:wrap}
footer{padding:12px 2%}
output{color:#68e3c7;font-variant-numeric:tabular-nums;min-width:9.2em}
button{font:inherit;color:inherit;background:#192b40;border:1px solid #385070;
padding:.38em .75em;cursor:pointer;border-radius:7px}
button:hover,button[aria-pressed=true]{background:#255652;border-color:#81d9ca}
#replay{background:#392937;border-color:#ff937c;color:#ffd6ce}
#replay:hover{background:#683433}
strong{color:#ff937c}a{color:#9dbeff}
@media(max-width:1000px){footer{justify-content:center;font-size:14px}}
</style>
<section>
<video muted playsinline controls loop autoplay src="V057_shift.mp4" aria-label="红块平移 3 厘米，左侧纯启发式 C，右侧神经策略 R12"></video>
<canvas id="detail" width="2576" height="720" hidden aria-hidden="true"></canvas>
</section>
<footer><div><strong>第 __STEP__ 步前平移 3 厘米</strong><output aria-live="off"></output></div>
<div><button id="replay">慢放红块抓取</button><button id="mark">停在扰动前一帧</button>
<button id="zoom" aria-pressed="false">放大抓取区 ×2</button></div>
<div><button id="prev">上一帧</button><button id="next">下一帧</button>
<button id="quarter" aria-pressed="false">¼ 倍速</button>
<button id="half" aria-pressed="false">半速</button>
<button id="normal" aria-pressed="true">原速</button></div>
<div><span>单独看</span><a href="V057_shift_C.mp4">C</a><a href="V057_shift_R12.mp4">R12</a></div></footer>
<script>
const v=document.querySelector("video"),out=document.querySelector("output"),fps=__FPS__,n=__COUNT__,eventStep=__STEP__;
const clamp=x=>Math.max(0,Math.min(n-1,x));
const index=()=>clamp(Math.floor(v.currentTime*fps+1e-5));
const byId=name=>document.getElementById(name);
const detail=byId("detail"),zoom=byId("zoom");
let enlarged=false;
function crop(){
  if(!enlarged||v.readyState<2) return;
  const ctx=detail.getContext("2d");
  // Identical static windows. Keep the source titles, time strip and centre gutter.
  for(const x of [0,1296]) ctx.drawImage(v,x+350,88+150,640,360,x,0,1280,720);
}
zoom.onclick=()=>{
  enlarged=!enlarged;
  zoom.setAttribute("aria-pressed",String(enlarged));
  zoom.textContent=enlarged?"恢复全景":"放大抓取区 ×2";
  detail.hidden=!enlarged;
  crop();
};
function show(i=index()){
  crop();
  out.textContent=v.error?"视频加载失败":(v.paused?"已暂停":"播放中")+"　"+(i+1)+" / "+n+" 帧";
}
function pauseAt(i){
  if(v.readyState===0) return;
  v.pause();v.currentTime=(clamp(i)+0.25)/fps;show();
}
byId("mark").onclick=()=>pauseAt(eventStep-2);
byId("prev").onclick=()=>pauseAt(index()-1);
byId("next").onclick=()=>pauseAt(index()+1);
byId("replay").onclick=()=>{
  v.currentTime=clamp(eventStep-1-Math.round(.5*fps))/fps;
  v.playbackRate=.25;v.play();
};
const speeds=[["normal",1],["half",.5],["quarter",.25]];
for (const [name,x] of speeds) byId(name).onclick=()=>{v.playbackRate=x;v.play()};
v.addEventListener("ratechange",()=>{
  for(const [name,x] of speeds) byId(name).setAttribute("aria-pressed",String(x===v.playbackRate));
});
for(const event of ["pause","playing","seeked","error"]) v.addEventListener(event,()=>show());
if(v.requestVideoFrameCallback){
  v.requestVideoFrameCallback(function tick(_, frame){
    show(clamp(Math.round(frame.mediaTime*fps)));v.requestVideoFrameCallback(tick);
  });
}else v.addEventListener("timeupdate",()=>show());
</script></html>
"""


def player():
    return PLAYER.replace("__STEP__",str(STEP)).replace("__COUNT__",str(h.TOTAL)).replace("__FPS__",str(h.FPS))


def export(base):
    paths = [base/name for name in (PAIR,*CLIPS.values())]
    receipt = base/QA
    with ZipFile(base/ARCHIVE) as z, TemporaryDirectory(dir=base) as temp:
        meta = metadata(z)
        counts = sum(p.exists() for p in paths)
        require(counts in (0,3), "Partial video export")
        candidates = paths if counts else [Path(temp)/p.name for p in paths]
        if not counts:
            encode(z,candidates)
        result = dict(**meta,**verify(z,candidates),titles=list(TITLES),notes=list(NOTES))
        if receipt.exists():
            require(json.loads(receipt.read_text(encoding="utf8")) == result, "Movie receipt mismatch")
        if not counts:
            for src,dst in zip(candidates,paths,strict=True):
                src.rename(dst)
        if not receipt.exists():
            with receipt.open("x",encoding="utf8") as f:
                json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    page = player()
    if "jump_mm" in meta:
        page = page.replace("步前平移 3 厘米", f'步前指令 30 mm · 步末 {meta["jump_mm"][1]:.2f} mm')
    (base/"play_shift.html").write_text(page,encoding="utf8")
    return result


if __name__ == "__main__":
    print(json.dumps({k:v for k,v in export(h.BASE).items() if k!="per_step_mae"}))
