"""Two sealed camera streams on one MP4 clock, plus the original network view.

Run python -B -m experiments hl_compare_video.py after both recordings are fetched.
Requires hl_movie's dependencies, Pillow and a Chinese font (HJEPA_CJK_FONT).
"""
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hl_movie as h
from hl_movie import require


NET = "v057_net_movie"
RIGHT_ARCHIVE = "v057_net_verify.zip"
REPAIR_SHA = "06100c62c2db8c9be5d074448363bb0c20b8728ee73c182415d9eb6753b90a76"
TITLES = ("纯启发式 C", "神经策略 R12 · INTACT + 反馈头")
NOTES = ("规则控制", "12.5% 参考")
GAP, TOP, BOTTOM = 16, 88, 56
BG, LIGHT = "#101C2C", "#F5F9FF"
ACCENTS = ("#68E3C7", "#9DBEFF")


def repaired(z):
    """Bind the original recording and failed verification to the CPU-only result."""
    def read(key):
        return json.loads(z.read(key))

    def digest(key):
        return sha256(z.read(key)).hexdigest()

    original, state = read("state.json"), read("repair/state.json")
    frozen = read("repair/plan.json")
    campaign = frozen["plan"]["campaign"]
    require(digest("repair/plan.json") == state["plan_sha256"] == REPAIR_SHA, "CPU plan")
    require(state["run_id"] == frozen["plan"]["run_id"] == "v057_net_verify" and
            state["status"] == "done" and state["events_sha256"] == digest("repair/events.json")
            and frozen["plan"]["budget"] == {"cpu":1} and state["remaining"] == {"cpu":0},
            "CPU verification incomplete")
    require(original["status"] == "blocked" and original["run_id"] == campaign["parent"] == NET
            and original["plan_sha256"] == digest("plan.json") == campaign["parent_plan"]
            and set(original["accepted"]) == {"unit","pilot","fit","evaluate"}, "Recording ledger")
    require(read("attempts/verify/1/receipt.json")["result"] == "failed", "Missing original failure")
    for key in z.namelist():
        if not key.startswith("repair/"):
            require(frozen["files"]["runs/research/"+NET+"/"+key] == digest(key), "Source "+key)
    accepted = state["accepted"]["verify"]
    folder = "repair/attempts/verify/1/"
    receipt = read(folder+"receipt.json")
    output = folder+"out/result.json"
    result = read(output)
    require(receipt["plan"] == result["plan"] == REPAIR_SHA and receipt["result"] == "accepted"
            and result["stage"] == "verify" and receipt["attempt"] == accepted["path"] == "attempts/verify/1"
            and accepted["hashes"] == receipt["hashes"] == {"result.json":digest(output)}
            and result["result"]["parent_plan"] == campaign["parent_plan"]
            and result["result"]["projection"]["after"] == 0., "CPU replay evidence")
    return result["result"]


def metadata(z, run):
    stamp = z.read("state.json")
    state = json.loads(stamp)
    require(state["run_id"] == run, "Wrong recording " + run)
    if run == NET and state["status"] == "blocked":
        repaired(z)
    else:
        require(state["status"] == "done", "Incomplete recording " + run)
    cfg = z.read(h.PREFIX+"config.json")
    hashes = state["accepted"]["evaluate"]["hashes"]
    require(sha256(cfg).hexdigest() == hashes["config.json"], "Config digest " + run)
    cfg = json.loads(cfg)
    job = cfg["job"]
    require(abs(cfg["dt"] - 1/h.FPS) < 1.e-7 and cfg["task"] == job["task"] == "sort_blocks"
            and len(job["seeds"]) == 1 and job["camera"] == "camera_front"
            and job["packets"]*5 == h.TOTAL, "Camera or clock")
    if run == NET:
        require(job["variant"] == "R12" and job["training"] == 3072, "Wrong network")
    return dict(run_id=run, state_sha256=sha256(stamp).hexdigest(), seed=job["seeds"][0],
                variant=job["variant"], training=job.get("training"))


def network_frames(z):
    """The original reader accepts only its own run ID. Check the second run separately."""
    state = json.loads(z.read("state.json"))
    metadata(z, NET)
    hashes = state["accepted"]["evaluate"]["hashes"]
    names = [f"front/{step:04d}.jpg" for step in range(1, h.TOTAL+1)]
    members = z.namelist()
    require(len(members) == len(set(members)), "Duplicate member")
    require(sorted(f for f in hashes if f.startswith("front/")) == names, "Frame manifest")
    require(sorted(f for f in members if f.startswith(h.PREFIX+"front/")) ==
            [h.PREFIX+f for f in names], "Frame inventory")
    for name in names:
        data = z.read(h.PREFIX+name)
        require(sha256(data).hexdigest() == hashes[name], "Frame digest " + name)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        require(frame is not None and frame.shape == (*h.SIZE[::-1], 3), "Frame shape " + name)
        yield frame


def font(size, bold=False):
    for name in (os.getenv("HJEPA_CJK_FONT"), "msyhbd.ttc" if bold else "msyh.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/System/Library/Fonts/PingFang.ttc"):
        if name:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    raise RuntimeError("Set HJEPA_CJK_FONT to a Chinese TrueType font")


def canvas_size():
    return 2*h.SIZE[0]+GAP, h.SIZE[1]+TOP+BOTTOM


def compose(left, right):
    """Only the labels and progress strip are drawn. Both cameras stay at native size."""
    width, height = canvas_size()
    w, _ = h.SIZE
    canvas = np.empty((height, width, 3), np.uint8)
    canvas[:] = (44, 28, 16)
    header = Image.new("RGB", (width, TOP), BG)
    draw = ImageDraw.Draw(header)
    title, small = font(42, True), font(29)
    for i, name in enumerate(TITLES):
        x = i*(w+GAP)
        draw.rounded_rectangle((x+28, 22, x+37, TOP-22), 4, fill=ACCENTS[i])
        require(draw.textlength(name, title)+draw.textlength(NOTES[i], small) < w-130, "Title overflow")
        draw.text((x+60, TOP//2), name, LIGHT, title, anchor="lm")
        draw.text((x+w-30, TOP//2), NOTES[i], ACCENTS[i], small, anchor="rm")
    canvas[:TOP] = np.asarray(header)[:, :, ::-1]
    for i, (a, b) in enumerate(zip(h.frames(left), network_frames(right), strict=True), 1):
        canvas[TOP:-BOTTOM, :w] = a
        canvas[TOP:-BOTTOM, w+GAP:] = b
        bar = Image.new("RGB", (width, BOTTOM), BG)
        draw = ImageDraw.Draw(bar)
        draw.text((28, BOTTOM//2), f"仿真步   {i:03d} / {h.TOTAL}", LIGHT, small, anchor="lm")
        draw.text((width-28, BOTTOM//2), f"{i/h.FPS:.2f} 秒    ·    {h.FPS} 帧/秒",
                  LIGHT, small, anchor="rm")
        draw.rounded_rectangle((320, 24, width-370, 32), 4, fill="#3B526C")
        x = 320+round((width-690)*i/h.TOTAL)
        draw.rounded_rectangle((320, 24, x, 32), 4, fill=ACCENTS[0])
        canvas[-BOTTOM:] = np.asarray(bar)[:, :, ::-1]
        yield canvas, b


def add_stream(out, size):
    stream = out.add_stream("libx264", rate=h.FPS)
    ctx = stream.codec_context
    ctx.width, ctx.height = size
    ctx.pix_fmt = "yuv420p"
    ctx.options = {"crf": "15", "preset": "veryfast", "threads": "4", "g": str(h.FPS)}
    return stream


def encode(left, right, pair_path, net_path):
    opts = dict(mode="w", format="mp4", options={"movflags": "+faststart"})
    with av.open(str(pair_path), **opts) as pair, av.open(str(net_path), **opts) as net:
        targets = [(pair, add_stream(pair, canvas_size())), (net, add_stream(net, h.SIZE))]
        for i, images in enumerate(compose(left, right)):
            for (out, stream), img in zip(targets, images, strict=True):
                frame = av.VideoFrame.from_ndarray(img, format="bgr24")
                frame.pts, frame.time_base = i, Fraction(1, h.FPS)
                out.mux(stream.encode(frame))
        for out, stream in targets:
            out.mux(stream.encode())


def decoded(path, size):
    with av.open(str(path)) as movie:
        require(len(movie.streams) == len(movie.streams.video) == 1, "Expected silent video")
        stream = movie.streams.video[0]
        require(stream.codec_context.name == "h264" and stream.average_rate == h.FPS, "Codec or FPS")
        require(stream.duration*stream.time_base == Fraction(h.TOTAL, h.FPS), "Stream duration")
        require(abs(movie.duration/av.time_base - h.TOTAL/h.FPS) < .002, "Container duration")
        for i, frame in enumerate(movie.decode(video=0)):
            require(frame.pts*frame.time_base == Fraction(i, h.FPS), f"Timestamp at {i+1}")
            require((frame.width, frame.height) == size and frame.format.name == "yuv420p"
                    and not frame.is_corrupt, f"Bad decoded frame {i+1}")
            yield frame.to_ndarray(format="bgr24")


def verify(left, right, pair_path, net_path):
    errors = {k: [] for k in ("left", "right", "network")}
    transitions = {k: [] for k in ("left", "right", "network")}
    w, _ = h.SIZE
    previous = {}
    streams = (h.frames(left), network_frames(right), decoded(pair_path, canvas_size()),
               decoded(net_path, h.SIZE))
    for i, (a, b, pair, net) in enumerate(zip(*streams, strict=True), 1):
        for label, src, actual in (("left", a, pair[TOP:-BOTTOM, :w]),
                                   ("right", b, pair[TOP:-BOTTOM, w+GAP:]),
                                   ("network", b, net)):
            diff = h.mae(src, actual)
            require(diff < 5, f"Source mismatch at {label} step {i}")
            errors[label].append(diff)
            if i > 1:
                transitions[label].append(h.mae(previous[label], actual))
            previous[label] = actual
    require(len(errors["left"]) == h.TOTAL, "Missing frames")
    return dict(frames=h.TOTAL, fps=h.FPS, duration_s=h.TOTAL/h.FPS, pts_verified=True,
                pair_size=list(canvas_size()), network_size=list(h.SIZE), per_step_mae=errors,
                max_mae={k:max(v) for k,v in errors.items()},
                changes={k:h.changes(v) for k,v in transitions.items()},
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (pair_path,net_path)})


PLAYER = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三色积木 · 同步对照</title>
<style>
*{box-sizing:border-box}
body{margin:0;height:100dvh;display:grid;grid-template-rows:minmax(0,1fr) auto;
background:#101c2c;color:#f5f9ff;font:16px "Microsoft YaHei",sans-serif}
video{width:100%;height:100%;object-fit:contain;background:#090f17}
footer,div{display:flex;align-items:center;justify-content:space-between;gap:.7rem;flex-wrap:wrap}
footer{padding:12px 2%}output{color:#68e3c7;font-variant-numeric:tabular-nums}
button{font:inherit;color:inherit;background:#192b40;border:1px solid #385070;
padding:.38em .8em;cursor:pointer;border-radius:7px}
button:hover,button[aria-pressed=true]{background:#255652;border-color:#81d9ca}
a{color:#9dbeff}
</style>
<video controls muted loop autoplay playsinline src="V057_compare.mp4" aria-label="纯启发式 C 与网络策略逐帧对照"></video>
<footer><div><strong>同步对照</strong><output aria-live="off"></output></div>
<div role="group" aria-label="跳到抓取前">
<span>跳到</span><button id="red">红块</button><button id="yellow">黄块</button><button id="green">绿块</button>
</div>
<div><button id="prev">上一帧</button><button id="next">下一帧</button>
<button id="slow" aria-pressed="false">半速</button><button id="normal" aria-pressed="true">原速</button>
<a href="V057_network.mp4">单看网络录像</a></div></footer>
<script>
const v=document.querySelector("video"),out=document.querySelector("output"),fps=__FPS__,n=__COUNT__;
const clamp=x=>Math.max(0,Math.min(n-1,x));
const index=()=>clamp(Math.floor(v.currentTime*fps+1e-5));
function show(i=index()){
  out.textContent=v.error?"视频加载失败":(v.paused?"已暂停":"播放中")+"　"+(i+1)+" / "+n+" 帧";
}
function step(by){
  if(v.readyState===0) return;
  v.pause();
  v.currentTime=(clamp(index()+by)+0.25)/fps;
  show();
}
function speed(x){v.playbackRate=x; v.play()}
// Look at the approach one and a third seconds after each scheduled dispatch.
for(const [name,q] of [["red",4],["yellow",32],["green",60]]){
  document.getElementById(name).onclick=()=>{
    v.currentTime=clamp(q*5+40)/fps;
    v.play();
  }
}
document.getElementById("prev").onclick=()=>step(-1);
document.getElementById("next").onclick=()=>step(1);
document.getElementById("slow").onclick=()=>speed(.5);
document.getElementById("normal").onclick=()=>speed(1);
v.addEventListener("ratechange",()=>{
  for(const [name,x] of [["normal",1],["slow",.5]])
    document.getElementById(name).setAttribute("aria-pressed",String(x===v.playbackRate));
});
for(const event of ["pause","playing","seeked","error"]) v.addEventListener(event,()=>show());
if(v.requestVideoFrameCallback){
  v.requestVideoFrameCallback(function tick(_, frame){
    show(clamp(Math.round(frame.mediaTime*fps)));
    v.requestVideoFrameCallback(tick);
  });
}else v.addEventListener("timeupdate",()=>show());
</script></html>
"""


def export(base):
    pair, net = base/"V057_compare.mp4", base/"V057_network.mp4"
    receipt = pair.with_suffix(".json")
    with ZipFile(base/(h.RUN+".zip")) as left, ZipFile(base/RIGHT_ARCHIVE) as right, \
            TemporaryDirectory(dir=base) as temp:
        a, b = metadata(left, h.RUN), metadata(right, NET)
        require(a["variant"] == "C" and a["seed"] == b["seed"], "Wrong policy or layout")
        require(pair.exists() == net.exists(), "Incomplete prior export")
        candidates = [pair, net]
        if not pair.exists():
            candidates = [Path(temp)/p.name for p in candidates]
            encode(left, right, *candidates)
        result = verify(left, right, *candidates)
        result.update(left=a, right=b, titles=list(TITLES), notes=list(NOTES))
        if receipt.exists():
            require(json.loads(receipt.read_text(encoding="utf8")) == result, "Receipt mismatch")
        for src, dst in zip(candidates, [pair, net], strict=True):
            if src != dst:
                src.rename(dst)
        if not receipt.exists():
            with receipt.open("x", encoding="utf8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    page = PLAYER.replace("__COUNT__", str(h.TOTAL)).replace("__FPS__", str(h.FPS))
    (base/"play_compare.html").write_text(page, encoding="utf8")
    return result


if __name__ == "__main__":
    print(json.dumps({k:v for k,v in export(h.BASE).items() if k != "per_step_mae"}))
