"""Encode the 590 recorded front frames in order and independently decode the MP4.

Run python -B -m experiments hl_movie.py after fetching v057_hl_movie.zip.
Requires PyAV with libx264, NumPy and OpenCV. No Isaac or policy execution.
"""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import av
import cv2
import numpy as np

BASE = Path("results/v057")
RUN = "v057_hl_movie"
PREFIX = "attempts/evaluate/1/out/"
TOTAL, FPS, SIZE = 590, 30, (1280, 720)
PLAYER = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三色积木逐帧录像 · 最终版 C</title>
<style>
*{box-sizing:border-box}
body{margin:0;height:100dvh;display:grid;grid-template-rows:minmax(0,1fr) auto;
background:#0c131c;color:#f4f8fd;font:16px "Microsoft YaHei",sans-serif}
video{width:100%;height:100%;object-fit:contain;background:black}
footer,div{display:flex;align-items:center;justify-content:space-between;gap:.75rem;flex-wrap:wrap}
footer{padding:10px 2%}output{color:#85dfd3;font-variant-numeric:tabular-nums}
button{font:inherit;color:inherit;background:#192b40;border:1px solid #385070;
padding:.38em .8em;cursor:pointer;border-radius:7px}
button:hover,button[aria-pressed=true]{background:#255652;border-color:#81d9ca}
</style>
<video controls muted loop autoplay playsinline src="V057_C_full.mp4" aria-label="双臂积木抓取和放置完整录像"></video>
<footer><div><strong>策略 C · 30 帧/秒</strong><output></output></div>
<div><button id="prev">上一帧</button><button id="next">下一帧</button>
<button id="slow" aria-pressed="false">半速</button><button id="normal" aria-pressed="true">原速</button></div></footer>
<script>
const v=document.querySelector("video"),label=document.querySelector("output");
const clamp=n=>Math.max(0,Math.min(589,n));
function show(){
  const n=clamp(Math.floor(v.currentTime*30+0.00001));
  label.textContent=v.error?"视频加载失败":(v.paused?"已暂停":"播放中")+"　"+(n+1)+" / 590 帧";
}
function step(by){
  v.pause();
  v.currentTime=(clamp(Math.floor(v.currentTime*30+0.00001)+by)+0.25)/30;
}
function speed(x){
  v.playbackRate=x;
  for(const [name,val] of [["normal",1],["slow",.5]]){
    document.getElementById(name).setAttribute("aria-pressed",String(x===val));
  }
  v.play();
}
document.getElementById("prev").onclick=()=>step(-1);
document.getElementById("next").onclick=()=>step(1);
document.getElementById("slow").onclick=()=>speed(.5);
document.getElementById("normal").onclick=()=>speed(1);
for(const event of ["pause","playing","seeked","timeupdate","error"]) v.addEventListener(event,show);
</script></html>
"""


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def frames(z):
    state = json.loads(z.read("state.json"))
    require(state["status"] == "done" and state["run_id"] == RUN, "Wrong or incomplete run")
    hashes = state["accepted"]["evaluate"]["hashes"]
    names = [f"front/{step:04d}.jpg" for step in range(1, TOTAL+1)]
    members = z.namelist()
    require(len(members) == len(set(members)), "Duplicate archive member")
    require(sorted(f for f in hashes if f.startswith("front/")) == names, "Frame manifest")
    require(sorted(f for f in members if f.startswith(PREFIX+"front/")) ==
            [PREFIX+f for f in names], "Frame inventory")
    for name in names:
        data = z.read(PREFIX+name)
        require(sha256(data).hexdigest() == hashes[name], "Frame digest " + name)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        require(img is not None and img.shape == (SIZE[1], SIZE[0], 3), "Frame shape " + name)
        yield img


def encode(z, path):
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=FPS)
        ctx = stream.codec_context
        ctx.width, ctx.height = SIZE
        ctx.pix_fmt = "yuv420p"
        ctx.options = {"crf": "15", "preset": "veryfast", "threads": "4"}
        for index, img in enumerate(frames(z)):
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


def mae(a, b):
    return cv2.norm(a, b, cv2.NORM_L1) / a.size


def changes(distances):
    return dict(pairs=len(distances), changed=sum(d > 0 for d in distances),
                repeated_at_steps=[i for i, d in enumerate(distances, 2) if d == 0],
                min_mae=min(distances), median_mae=float(np.median(distances)),
                max_mae=max(distances))


def verify(z, path):
    errors, source, decoded = [], [], []
    with av.open(str(path)) as movie:
        require(len(movie.streams) == len(movie.streams.video) == 1, "Expected silent video")
        stream = movie.streams.video[0]
        require(stream.codec_context.name == "h264" and stream.average_rate == FPS, "Codec or FPS")
        require(stream.duration * stream.time_base == Fraction(TOTAL, FPS), "Stream duration")
        require(abs(movie.duration / av.time_base - TOTAL/FPS) < .002, "Container duration")
        pairs = zip(frames(z), movie.decode(video=0), strict=True)
        for i, (original, frame) in enumerate(pairs):
            require(frame.pts * frame.time_base == Fraction(i, FPS), f"Timestamp at {i+1}")
            require((frame.width, frame.height) == SIZE and frame.format.name == "yuv420p"
                    and not frame.is_corrupt, f"Bad decoded frame {i+1}")
            actual = frame.to_ndarray(format="bgr24")
            errors.append(mae(original, actual))
            if i:
                source.append(mae(previous_original, original))
                decoded.append(mae(previous_actual, actual))
            previous_original, previous_actual = original, actual
        require(len(errors) == TOTAL, "Frame count")
        require(max(errors) < 5, f"High compression error at {np.argmax(errors)+1}")
    return dict(run_id=RUN, frames=len(errors), fps=FPS, size=list(SIZE), codec="h264",
                duration_s=TOTAL/FPS, source_changes=changes(source), decoded_changes=changes(decoded),
                max_mae=max(errors), per_step_mae=errors, sha256=sha256(path.read_bytes()).hexdigest())


def export(base):
    archive = base / (RUN + ".zip")
    target = base / "V057_C_full.mp4"
    receipt = target.with_suffix(".json")
    with ZipFile(archive) as z, TemporaryDirectory(dir=base) as folder:
        candidate = Path(folder) / target.name
        if target.exists():
            candidate = target
        else:
            encode(z, candidate)
        proof = verify(z, candidate)
        proof["state_sha256"] = sha256(z.read("state.json")).hexdigest()
        if receipt.exists():
            require(json.loads(receipt.read_text(encoding="utf8")) == proof,
                    "Existing receipt differs")
        if candidate != target:
            candidate.rename(target)
        if not receipt.exists():
            with receipt.open("x", encoding="utf8") as f:
                json.dump(proof, f, indent=2, allow_nan=False)
    return proof


if __name__ == "__main__":
    summary = export(BASE)
    (BASE/"play_full.html").write_text(PLAYER, encoding="utf8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_step_mae"}))
