"""Side-by-side playback of the slot-7 placement intervention from bench44.

Run from the project root: python src/film50.py

All three columns use the same clock. Only first-episode images are eligible;
past a termination the final pre-command view is explicitly marked frozen.
The score comes from results.json, never from the visual placement verifier.
"""
from functools import lru_cache
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from video44 import episodes


ROOT = Path("runs")
OUT = ROOT/"v050_report"
FONT = "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc"
SLOT, SEED, FPS = 7, 43, 6
SIZE = 1920, 1080
METHODS = (
    ("skills", "原子技能，默认完成"),
    ("verified", "原子技能 + 独立验证"),
    ("full", "独立验证 + 学习恢复头"),
)
LIGHT, GRAY = "#f2f8fb", "#b8cada"
AQUA, BLUE, AMBER, RED = "#67e3ca", "#94c7ff", "#ffcf80", "#ffa69c"
BG, PANEL, RAIL = "#0b1927", "#152a3e", "#36506a"
STAGE = dict(settle="初始定位", approach="接近", descend="下降", align="对准",
             close="闭爪", squeeze="夹紧", lift="抬升", check="检查夹持",
             carry="搬运", lower="放低", pause="稳定", open="松爪",
             free="等待落稳", clear="抬臂", retreat="撤臂", back="撤回复位",
             secure="补夹", verify="夹持复核", observe="重新观察", rise="退回",
             reopen="重新张开", return_low="放低后松爪", finished="控制序列结束")
COLORS = ("红块", "黄块", "绿块")


@lru_cache(None)
def face(size):
    return ImageFont.truetype(FONT, size)


def label(d, x, y, words, size, color=LIGHT, width=580, anchor="lm"):
    while size > 13 and d.textlength(words, font=face(size)) > width:
        size -= 1
    d.text((x,y), words, font=face(size), anchor=anchor, fill=color)


def load(method):
    folder = ROOT/("v050_"+method)
    result, rows = next(episodes(folder, [SLOT]))
    if (result["case"] != "short_place" or result["seed"] != SEED
            or result["variant"] != method or not 0 < result["steps"] <= 600):
        raise ValueError(f"{folder}: not the expected first-episode intervention")
    if not any("short_place" in row["stress"] for row in rows):
        raise ValueError(f"{folder}: no recorded placement intervention")
    timeline = []
    pending, last = False, None
    history = []
    for row in rows:
        step = row["q"]*5
        injected = "short_place" in row["stress"]
        if injected and not last:
            history.append((step,"红块放置指令开始偏移",AMBER))
        last = injected
        for e in row["events"]:
            kind = e["kind"]
            if kind == "released" and e["color"] == "red":
                history.append((step,"红块松爪动作已执行",GRAY))
            if kind == "assumed_done" and e["item"] == 0:
                history.append((step,"未经视觉核对，红块记为完成",AMBER))
            if kind == "verification" and e["item"] == 0:
                status = e["status"]
                if status == "unknown" and not pending:
                    history.append((step,"红块位置未确认，继续观察",GRAY))
                elif status == "rejected":
                    history.append((step,"视觉判定红块在纸外",RED))
                elif status == "confirmed":
                    history.append((step,"视觉确认红块位于同色纸内",AQUA))
                pending = status == "unknown"
            if kind == "requeue" and e["item"] == 0:
                history.append((step,"红块重新加入任务队列",AMBER))
            if kind == "dispatch" and e["job"]["object"] == "red" and e["job"]["correction"]:
                history.append((step,"开始重新定位红块",BLUE))
            if kind == "missing" and e["color"] == "red":
                history.append((step,"红块重新定位失败，序列终止",RED))
            if kind == "reacquired" and e["color"] == "red":
                history.append((step,"重新找到红块，准备重抓",BLUE))
            if kind == "grasp" and e["color"] == "red" and any(x[1]=="开始重新定位红块" for x in history):
                history.append((step,"夹持检测通过，开始搬运" if e["verdict"]=="loaded" else "未通过夹持检测",AQUA))
            if kind == "verification" and e["item"] == 2 and e["status"] == "rejected":
                obj=row["objects"]
                fits=all(abs(a-b)<limit for a,b,limit in zip(obj["green_brick"],obj["green_paper"],(.08,.12,.04)))
                history.append((step,"误判绿块在纸外，绿块排到红块前" if fits else "绿块也被判在纸外",AMBER))
        timeline.append(history.copy())
    return dict(folder=folder, result=result, rows=rows, timeline=timeline)


def keyframe(clips):
    """Select one shared instant after the recorded red decisions, if possible."""
    common = min(len(c["rows"]) for c in clips)
    points = []
    for c in clips:
        marks = [row["q"] for row in c["rows"] for e in row["events"]
                 if (e["kind"] == "assumed_done" and e["item"] == 0)
                 or (e["kind"] == "verification" and e["item"] == 0 and e["status"] != "unknown")
                 or (e["kind"] == "released" and e["color"] == "red")]
        if marks:
            points.append(max(marks))
    return min(common-1, max(points)+4) if points else common-1


def camera(clip, row):
    path = clip["folder"]/f"{SLOT}_{row['q']:03}_0.jpg"
    with Image.open(path) as img:
        front = img.convert("RGB")
    if front.width*9 != front.height*16:
        raise ValueError(f"unexpected front camera aspect ratio: {path}")
    # Fixed crop of the front camera around the target paper, not a segmentation.
    crop = front.crop(tuple(round(v*s) for v,s in zip((700/1280,140/720,1160/1280,460/720),
                                                       (front.width,front.height)*2)))
    return (front.resize((608,342),Image.Resampling.LANCZOS),
            crop.resize((253,176),Image.Resampling.LANCZOS))


def panel(image, d, i, clip, q, still):
    x = 24+632*i
    method, title = METHODS[i]
    result = clip["result"]
    frozen = q >= len(clip["rows"])
    idx = min(q, len(clip["rows"])-1)
    row = clip["rows"][idx]
    step = 5*idx
    d.rectangle((x,136,x+607,978),fill=PANEL)
    label(d,x+15,169,title,26,width=405)
    label(d,x+591,169,method,20,GRAY,155,"rm")
    front, close = camera(clip,row)
    image.paste(front,(x,201))
    if frozen:
        flag, hue = f"已结束    定格于第 {step} 步", GRAY
    elif "short_place" in row["stress"]:
        flag, hue = "人为偏移指令", AMBER
    else:
        flag, hue = "常规指令", AQUA
    length = round(d.textlength(flag, font=face(18)))+28
    d.rectangle((x,201,x+length,238),fill=BG)
    label(d,x+14,219,flag,18,hue)
    image.paste(close,(x+340,560))
    label(d,x+16,578,"本帧后下发的动作" if not frozen else "最后一包动作",18,GRAY,310)
    stage = STAGE.get(row["stage"], row["stage"])
    if row["leg"] and row["stage"] not in ("finished","settle","observe"):
        arm = ("左臂","右臂")[row["arm"]]
        stage = f'{arm}    {COLORS[row["color"]]}    {stage}'
    label(d,x+16,617,stage,24,LIGHT,310)
    # Positions are annotations from the archived simulator observations only.
    obj = row["objects"]
    delta = [1000*(a-b) for a,b in zip(obj["red_brick"][:2],obj["pink_paper"][:2])]
    label(d,x+16,676,"红块相对红纸的偏移（毫米）",17,GRAY,310)
    label(d,x+16,712,f"X  {delta[0]:+.1f}     Y  {delta[1]:+.1f}",22,BLUE,310)
    d.line((x+16,750,x+591,750),fill=RAIL,width=1)
    label(d,x+16,775,"放置与纠错记录",18,GRAY)
    history = clip["timeline"][idx]
    # Keep the initial rejection and correction dispatch on the still as well.
    visible = history[-3:]
    rejected = next((entry for entry in history if entry[1]=="视觉判定红块在纸外"),None)
    dispatched = next((entry for entry in history if entry[1]=="开始重新定位红块"),None)
    if rejected and dispatched and history[-1] != dispatched:
        visible = [rejected,dispatched,history[-1]]
    elif rejected and rejected not in visible:
        visible = [rejected]+visible[-2:]
    if not visible:
        label(d,x+16,831,"尚未开始放置",21,GRAY)
    for j,(at,note,color) in enumerate(visible):
        y = 811+34*j
        label(d,x+16,y,f"{at} 步",19,GRAY,92)
        label(d,x+118,y,note,21,color,473)
    d.line((x+16,909,x+591,909),fill=RAIL,width=1)
    label(d,x+16,943,"官方首回合",19,GRAY)
    if still or frozen:
        n = result["steps"]
        outcome = "达标" if result["success"] else ("超时" if n == 600 else "未达标")
        label(d,x+591,943,f"{n} 步   {outcome}",26,AQUA if result["success"] else RED,398,"rm")
    else:
        label(d,x+591,943,"进行中",21,GRAY,398,"rm")


def render(clips, q, still=False):
    image = Image.new("RGB",SIZE,BG)
    d = ImageDraw.Draw(image)
    elapsed = min(q*5,max(c["result"]["steps"] for c in clips))
    label(d,25,42,"V0.5    /    布局 43     放偏红块后，机器人会重新放置吗？",34,LIGHT,1340)
    stamp = "同步关键帧" if still else "同步回放"
    label(d,1896,42,f"{stamp}    第 {elapsed} 步    {elapsed/30:.2f} 秒",24,AQUA,520,"rm")
    label(d,25,98,"sort_blocks    /    指定诊断    首次搬运红块时，放置目标沿 X 轴偏移 −105 毫米。三组使用同一扰动，后续不再注入。",22,AMBER,1850)
    for i,clip in enumerate(clips):
        panel(image,d,i,clip,q,still)
    d.rectangle((24,1001,1895,1007),fill=RAIL)
    if elapsed:
        d.rectangle((24,1001,24+round(1871*elapsed/600),1007),fill=AQUA)
    explanation = "底部为最终成绩。" if still else "回合结束后标出成绩并定格末次查询。"
    label(d,25,1041,"每 5 步记录一次前视图，右下小图为同帧红纸区域。X、Y 偏移由仿真记录事后计算，不参与控制。"+explanation,20,GRAY,1850)
    return image


def main():
    import imageio_ffmpeg, argparse
    global METHODS
    parser=argparse.ArgumentParser()
    parser.add_argument('--retry',action='store_true')
    retry=parser.parse_args().retry
    if retry:
        METHODS=(("noactor","末点插值，两处均关闭"),("headonly","末点插值，恢复用 INTACT"),
                 ("full","轨迹与恢复均用 INTACT"))
    name="retry" if retry else "placement"
    clips = [load(m) for m,_ in METHODS]
    OUT.mkdir(parents=True,exist_ok=True)
    at = min(len(c["rows"]) for c in clips)-1 if retry else keyframe(clips)
    render(clips,at,still=True).save(OUT/(name+".png"))
    mp4 = OUT/(name+".mp4")
    # Two seconds of labelled end cards make the official outcomes readable.
    count = max(len(c["rows"]) for c in clips)+2*FPS
    writer = imageio_ffmpeg.write_frames(str(mp4),SIZE,fps=FPS,codec="libx264",
                quality=8,pix_fmt_in="rgb24",pix_fmt_out="yuv420p",macro_block_size=2,
                output_params=["-threads","2","-movflags","+faststart"])
    writer.send(None)
    try:
        for q in range(count):
            writer.send(render(clips,q).tobytes())
    finally:
        writer.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(mp4))
    if frames != count:
        raise RuntimeError(f"expected {count} video frames, found {frames}")
    for clip in clips:
        print(clip["result"],clip["timeline"][-1])
    print(mp4,frames,seconds,"keyframe step",at*5)


if __name__ == "__main__":
    main()
