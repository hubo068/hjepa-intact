"""Six synchronized camera streams, first scheduled test layout only.

Run after audit53.py at the project root. Requires the original JPEGs, measured
arm data and object centres. Poses are only read here, after the trials.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from score51 import _tcp


OUT = Path("runs/v052p_report")
INK, SEA, MUTED, SNOW = "#10283c", "#80ecd1", "#c1d4e2", "#f8fbfd"
GOLD = "#ffd48d"
METHODS = (("Full", "联合微调 · 右臂"), ("BC", "行为克隆 · 右臂"), ("Old", "原 T3 · 双臂输出"))


def read(file):
    return Path(file).read_text(encoding="utf8")


@lru_cache(None)
def font(n):
    for p in ("/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "C:/Windows/Fonts/msyh.ttc"):
        if Path(p).is_file():
            return ImageFont.truetype(p, n)
    raise FileNotFoundError("Chinese sans-serif font required")


def label(d, x, y, text, n=22, color=SNOW, anchor="lm"):
    d.text((x,y), text, font=font(n), anchor=anchor, fill=color)


def assignment(scores):
    """Select by frozen test order rather than ranking or filtering outcomes."""
    plan = json.loads(read("logs/v052p_plan.json"))
    seed = plan["split"]["test"][0]
    for color in (0, 2):
        for method, _ in METHODS:
            jobs = [j for j in plan["jobs"] if j["split"] == "test"
                    and j["label"] == method and j["color"] == color and j["seeds"][0] == seed]
            matches = [s for s in scores["rows"] if s["seed"] == seed and s["label"] == method
                       and s["color"] == color]
            if (len(matches) != 1 or len(jobs) != 1 or matches[0]["slot"] != 0
                    or matches[0]["run"] != jobs[0]["name"] or matches[0]["arm"] != 1):
                raise ValueError("Cannot match preselected first test layout")
            yield matches[0]


def clip(score):
    name = score["run"]
    if not name.startswith("v052p_test_") or Path(name).name != name:
        raise ValueError(name)
    root = Path("runs")/name
    color = score["color"]
    centers = np.load(root/"centers.npy", allow_pickle=False)[:, 0, color].astype(float)
    arm = np.load(root/"measured.npy", allow_pickle=False)[:, 0, 7:14].astype(float)
    if arm.shape != (140,7) or centers.shape != (140,3):
        raise ValueError(name+" missing measured control samples")
    # JPEG q was recorded after 5*q commands. Arrays begin AFTER command one.
    dist = np.linalg.norm(_tcp(arm)-centers, axis=1)*1000
    lift = (centers[:,2]-centers[19,2])*1000
    np.testing.assert_allclose([dist[79], lift[20:].max()],
                               [score["live80_mm"], score["lift_mm"]], atol=.002, rtol=0.)
    held = (dist[20:135] <= 40.00001) & (lift[20:135] >= 19.99999)
    if bool(held[-1]) != score["held_at_last"] or score["final"] != (score["success"] and held[-1]):
        raise ValueError(name+" inconsistent final hold")
    return root, score, dist, lift


def result(r):
    if r["multi"]:
        return "多抓", GOLD
    if r["wrong"]:
        return "错色", GOLD
    if r["final"]:
        return "稳定抓对，末次仍持有", SEA
    if r["success"]:
        return "曾稳定抓对，末次未持有", GOLD
    return "未稳定抓对", GOLD


def render(clips, q, final=False):
    width, height = 1920, 1080
    canvas = Image.new("RGB", (width,height), INK)
    d = ImageDraw.Draw(canvas)
    seed = clips[0][1]["seed"]
    step = q*5
    # Label the last executed step at the time of each camera observation.
    phase = "末次计分" if final else ("落稳" if step<=20 else "接近" if step<=80
                                    else "闭爪" if step<=95 else "抬升与保持")
    label(d, 24, 43, "同一布局，两种指令的实际抓取过程", 37)
    label(d, 1896, 45, f"布局 {seed}     /     {phase}     /     第 {step} 步     /     {step/30:.2f} 秒", 24, SEA, "rm")
    for k, (root, row, dist, lift) in enumerate(clips):
        i, j = k%3, k//3
        x, y = 24+630*i, 145+433*j
        method, description = METHODS[i]
        if row["label"] != method or row["color"] != 2*j or row["seed"] != seed:
            raise ValueError("Mismatched stream order")
        if j == 0:
            label(d, x+306, 105, f"{method}    {description}", 28, SEA if i==0 else SNOW, "mm")
        with Image.open(root/f"0_{q:03d}_0.jpg") as im:
            frame = ImageOps.pad(im.convert("RGB"), (612,344), method=Image.Resampling.LANCZOS,
                                 color="#091e31")
        canvas.paste(frame, (x,y))
        d.rectangle((x,y,x+128,y+43),fill="#9c2639" if j==0 else "#00644c")
        label(d,x+64,y+21,"指定红块" if j==0 else "指定绿块",22,SNOW,"mm")
        if q>=4:
            rise = lift[step-1]
            dz = "0" if abs(rise)<.5 else f"{rise:+.0f}"
            label(d, x+4, y+369, f"夹持点距离  {dist[step-1]:.0f} mm      目标抬升  {dz} mm", 22, MUTED)
        else:
            label(d, x+4, y+369, "第 20 步记录落稳高度", 21, MUTED)
        if final:
            message, col = result(row)
            label(d, x+4, y+404, message, 23, col)
        elif q>=4:
            label(d, x+4, y+404, "右臂实测值", 20, "#88a6bc")
    d.rectangle((24,1010,1895,1015), fill="#486579")
    d.rectangle((24,1010,24+round(1871*q/27),1015), fill=SEA)
    label(d, 24,1047, "官方仿真前视图    /    首个预定布局    /    同排同目标，每列独立复位    /    每秒 6 帧    /    距离和抬升为事后测量    /    第 135 步为最后计分点", 21, MUTED)
    return canvas


def main():
    import imageio_ffmpeg as ff
    scores = json.loads(read(OUT/"scores.json"))
    clips = [clip(row) for row in assignment(scores)]
    poster = render(clips, 27, True)
    poster.save(OUT/"comparison.png")
    file = OUT/"comparison.mp4"
    encoder = ff.write_frames(str(file), (1920,1080), fps=6, codec="libx264",
                              pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
                              macro_block_size=2, output_params=["-threads","2","-movflags","+faststart"])
    encoder.send(None)
    try:
        for q in range(28):
            encoder.send(render(clips, q).tobytes())
        last = poster.tobytes()
        for _ in range(12):
            encoder.send(last)
    finally:
        encoder.close()
    frames, seconds = ff.count_frames_and_secs(str(file))
    if frames != 40:
        raise ValueError("Video encoder did not return all 40 frames")
    print("FILM53", file, clips[0][1]["seed"], frames, seconds, flush=True)


if __name__ == "__main__":
    main()
