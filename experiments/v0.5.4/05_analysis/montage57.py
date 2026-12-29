"""A10 project root: python -B src/montage57.py --block RUN 0 --fruit RUN 1 --button RUN 2

Read three caller-selected bench57 episodes. No model, generated frames or
implicit best-case selection. See PNG metadata 'sources' for the evidence.
"""
import argparse
import hashlib
import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin


ROOT = Path(__file__).resolve().parent
if ROOT.name == "src":
    ROOT = ROOT.parent
RUNS = ROOT / "runs"
OUT = RUNS / "v054_report" / "montage.png"
TASKS = {"block": "sort_blocks", "fruit": "fruits_to_basket", "button": "buttons_contact"}
COLORS = ("红", "黄", "绿")
BUTTONS = ("绿", "粉", "蓝")
STAGES = dict(approach="接近", descend="下降", align="对准", close="闭爪", squeeze="夹紧",
              lift="抬升", check="保持", raise_="抬高", carry="搬运", lower="放低",
              pause="停留", settle_over="篮上停留", open="张爪", free="松开", clear="移开",
              retreat="撤回", wait="等待", idle="停留", settle="准备")
STAGES["raise"] = STAGES.pop("raise_")
NAVY, INK, MUTED, MINT = "#132f45", "#173650", "#4d6779", "#8debd7"
ACCENTS = ("#007468", "#356aa0", "#a0471c")


def require(test, msg):
    if not test:
        raise ValueError(msg)


@lru_cache(None)
def font(n):
    # Same Chinese typefaces and lookup order as report54.py.
    for p in ("/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "C:/Windows/Fonts/msyh.ttc"):
        if Path(p).is_file():
            return ImageFont.truetype(p, n)
    raise FileNotFoundError("Chinese font unavailable")


def stage(label):
    if label in STAGES:
        return STAGES[label]
    m = re.fullmatch(r"(aim|press|hold|clear|back)([012])", label)
    require(m is not None, f"未知动作阶段 {label}")
    action = dict(aim="对准", press="下压", hold="保持", clear="抬离", back="撤回")[m[1]]
    return f"{BUTTONS[int(m[2])]}键 · {action}"


def jpeg(path):
    # Decode original bytes as RGB exactly once, without BGR conversion.
    payload = path.read_bytes()
    require(payload.startswith(b"\xff\xd8") and payload.rstrip().endswith(b"\xff\xd9"),
            f"{path} 不是完整 JPEG")
    with Image.open(io.BytesIO(payload)) as source:
        source.load()
        im = source.convert("RGB")
    require(min(im.size) >= 64 and np.asarray(im.resize((64, 48))).std() > 3,
            f"{path} 画面近乎空白")
    return im, hashlib.sha256(payload).hexdigest()


def choose(folder, slot, kind, trace, end, stride, override, order):
    frames = [q for q in range(stride, end+1, stride)
              if (folder / f"{slot}_{q:03}_0.jpg").is_file()]
    if end >= 5 and end not in frames and (folder / f"{slot}_{end:03}_0.jpg").is_file():
        frames.append(end)
    require(len(frames) >= 4, f"{folder} 所选间隔下的有效前视图不足四帧")
    if override:
        require(all(q in frames for q in override) and sorted(set(override)) == override,
                "手选需四个严格递增的已保存包号，且匹配 --stride 或末帧")
        return override

    def anchor(labels, middle=False):
        # JPEG q follows execution of the command logged at q-1.
        steps = [q+1 for q, row in trace.items() if q < end and row["stage"] in labels]
        require(steps, f"{folder} 槽 {slot} 未执行 {labels}")
        return float(np.median(steps)) if middle else max(steps)

    if kind == "button":
        desired = [anchor([f"press{c}", f"hold{c}"], True) for c in order]
    else:
        desired = [anchor(["close", "squeeze"]), anchor(["carry"], True), anchor(["open"])]
    picked = []
    for j, target in enumerate(desired):
        options = [q for q in frames[:len(frames)-3+j] if not picked or q > picked[-1]]
        q = min(options, key=lambda k: (abs(k-target), -k))
        require(abs(q-target) <= stride,
                f"{folder} 事件附近缺图，试用 --stride 10 或手选包号")
        picked.append(q)
    return picked + [frames[-1]]


def motion(data, names, slot, obj, end):
    hits = [idx for idx, key in enumerate(names) if key == obj]
    if not hits and obj == "apple":
        hits = [idx for idx, key in enumerate(names) if "apple" in key.lower() and "pineapple" not in key.lower()]
    if len(hits) != 1:
        return ""
    xyz = data["objects"][19:end*5, slot, hits[0], :3].astype(float)
    if not np.isfinite(xyz).all():
        return ""
    rise = (xyz[:,2].max()-xyz[0,2])*1000
    move = np.linalg.norm(xyz[-1,:2]-xyz[0,:2])*1000
    return f"物体最高升幅 {rise:.0f} mm    末帧水平位移 {move:.0f} mm"


def read_case(kind, pair, stride, override, front):
    name, index = pair
    slot = int(index)
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name), "输入应为 runs 下的目录名")
    folder = RUNS / name
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
    job = cfg["job"]
    require(cfg["task"] == TASKS[kind] and job["mode"] == kind, f"{name} 任务或控制器不匹配")
    require(0 <= slot < len(job["seeds"]), f"{name} 槽号无效")
    seed = job["seeds"][slot]
    with (folder / "trace.jsonl").open(encoding="utf8") as file:
        records = [v for v in map(json.loads, file) if v["i"] == slot]
    require([v["q"] for v in records] == list(range(job["packets"])), f"{name} 动作日志不连续")
    trace = {v["q"]: v["meta"] for v in records}
    order = None
    with np.load(folder / "state.npz", allow_pickle=False) as data:
        done = data["done"][:,slot]
        require(len(done) == 5*job["packets"], f"{name} 仿真步数与日志不符")
        # bench57 logs the observation after env.step, possibly already reset.
        stops = np.flatnonzero(done.reshape(len(done), -1).any(axis=1))
        end = int(stops[0]//5) if len(stops) else job["packets"]
        require(end >= 5, f"{name} 槽 {slot} 在第 5 包之前已复位")
        if kind == "button":
            order = job["policy"]["orders"][slot]
            require(sorted(order) == [0,1,2], "按钮指令必须包含三种颜色")
            title = "按钮接触"
            summary = "给定顺序    " + " → ".join(BUTTONS[c] for c in order)
            f = data["force"][:end*5,slot]
            require(f.ndim == 2 and f.shape[1] == 3, "需要三列按钮接触力")
            seen = int(np.sum(np.any(np.isfinite(f) & (f > 1.), axis=0)))
            measured = f"修复分支  ·  {seen}/3 键测到接触力超过 1.0"
        elif kind == "block":
            c = int(trace[4]["c"])
            title = f"单块放置  /  {COLORS[c]}块"
            mixed = any(r.get("use_intact") for q,r in trace.items() if q < end)
            summary = "INTACT 拾取 + 几何搬运与放置" if mixed else "几何拾取、搬运与放置"
            measured = motion(data, cfg["objects"], slot, ("red","yellow","green")[c]+"_brick", end)
        else:
            title = "单苹果入篮"
            summary = "视觉定位苹果 + 固定篮上释放点"
            measured = motion(data, cfg["objects"], slot, "apple", end)
    picked = choose(folder, slot, kind, trace, end, stride, override, order)
    if picked[-1] < end and kind != "button":
        measured = measured.replace("末帧", "记录末端")
    info = dict(kind=kind, run=name, slot=slot, seed=seed, title=title, summary=summary,
                measured=measured, end=end, dt=cfg["dt"], order=order, frames=[])
    images, hashes = [], set()
    for j, q in enumerate(picked):
        meta = trace[q-1]
        label = meta["stage"]
        arm = meta.get("a")
        if kind == "button" and label[-1:] in ("0", "1", "2"):
            leg = next((p for p in meta["plan"] if p and p["c"] == int(label[-1])), None)
            arm = leg["a"] if leg else None
        wrist = 0 if arm is None else 1+int(arm)
        cam = 0
        if not front and wrist in (1,2) and (j < 3 if kind == "button" else j == 0):
            if (folder / f"{slot}_{q:03}_{wrist}.jpg").is_file():
                cam = wrist
        path = folder / f"{slot}_{q:03}_{cam}.jpg"
        image, checksum = jpeg(path)
        require(checksum not in hashes, f"{path} 与本行已选画面完全相同，请核查或手选其他包号")
        hashes.add(checksum)
        images.append(image)
        info["frames"].append(dict(q=q, stage=stage(label), camera=("前视","左腕","右腕")[cam],
                                   file=path.name, sha256=checksum))
    return info, images


def measured_summary(info):
    """Use exactly the study's independent per-slot audit if requested."""
    from measure57 import analyze
    r = next(row for row in analyze(info["run"]) if row["slot"] == info["slot"])
    require(r["seed"] == info["seed"] and r["mode"] == info["kind"], "独立评分与案例不匹配")
    if r["reset_at"] is not None:
        return "提前复位，仅展示复位前画面"
    if r["mode"] == "button":
        result = "接触代理通过" if r["ordered_proxy"] else "接触代理未通过"
        if r["match"] is None:
            return "接触次序证据不足"
        order = " → ".join(BUTTONS[c] for c in r["order"][:5]) or "无"
        if len(r["order"]) > 5:
            order += f" … 共{len(r['order'])}次"
        return f"实测接触    {order}    /    {result}"
    if r["mode"] == "block":
        piece, passed = r["pieces"][0], r["pass_all"]
        checks = {"抓起": piece["held"], "搬运": piece["carry"],
                  "释放": piece["released"], "放稳": piece["stable"]}
    else:
        passed = r["apple_pass"]
        checks = {"定位": r["visible"], "抓起": r["apple_held"], "释放": r["apple_released"],
                  "篮内稳定": r["apple_stable"], "排除面包误入": not r["bread_stray"]}
    checks["撤回"] = r["retract"]
    if passed:
        return "单物通过    /    放稳并撤回" if r["mode"] == "block" else "单果通过    /    篮内稳定并撤回"
    return "未通过    /    " + "、".join(k for k,v in checks.items() if not v)


def draw(rows):
    width, height = 2400, 1640
    image = Image.new("RGB", (width, height), "#eef3f6")
    d = ImageDraw.Draw(image)

    def text(x, y, value, n, color=INK, limit=None, right=False):
        if limit:
            while n > 19 and d.textlength(value, font=font(n)) > limit:
                n -= 1
            require(d.textlength(value, font=font(n)) <= limit, f"文字过长 {value}")
        d.text((x,y), value, font=font(n), fill=color, anchor="rm" if right else "lm")

    d.rectangle((0,0,width,147), fill=NAVY)
    text(48,53,"三项任务的仿真实测回放",55,"white")
    text(48,111,"V0.5.4    /    Isaac Sim    /    每项选取一局，不能据此估计成功率",30,MINT)
    text(2352,55,"按时间从左向右阅读",34,"white",right=True)
    text(2352,110,"包号对应观测时刻，阶段取自刚执行的动作包",28,"#cadee9",right=True)
    for row, (info, images) in enumerate(rows):
        y = 167 + 456*row
        c = ACCENTS[row]
        d.rectangle((30,y,2370,y+438), fill="white")
        d.rectangle((30,y,40,y+438), fill=c)
        text(62, y+36, f"0{row+1}",32,c)
        text(128, y+36, info["title"],37,INK,365)
        text(528, y+36, info["summary"],31,c,645)
        text(1210, y+36, info["measured"],29,INK,700)
        text(2340, y+36, f"布局 {info['seed']}    槽 {info['slot']}",26,MUTED,398,True)
        for j, (im, frame) in enumerate(zip(images,info["frames"])):
            x = 60 + j*573
            image.paste(ImageOps.pad(im, (560,315), method=Image.Resampling.LANCZOS,
                                     color="#e1e9ee"), (x,y+65))
            text(x+3, y+407, frame["stage"],30,INK,286)
            text(x+556, y+407, f"{frame['camera']}    第 {frame['q']} 包",26,MUTED,258,True)
    d.rectangle((0,1535,width,height), fill=NAVY)
    text(48,1568,"按钮使用接触传感器修复分支。给定的颜色顺序是控制指令，接触力无法证明开关触发、顺序正确或自主读卡。",30,"white")
    detail = ("单物结果由独立轨迹评测给出，不能代表三色分拣或多水果整局成绩。"
              if rows[0][0].get("audit") else "高度与位移以第 4 包的物体根位置为基准，阶段名称不代表对应技能已成功。")
    text(48,1612,"积木和苹果只展示单物动作。" + detail,27,"#cadee9")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in TASKS:
        parser.add_argument("--"+key, required=True, nargs=2, metavar=("RUN", "I"))
        parser.add_argument("--"+key+"-q", nargs=4, type=int, metavar="Q",
                            help="override four displayed packet numbers")
    parser.add_argument("--stride", type=int, choices=(5,10), default=5)
    parser.add_argument("--front", action="store_true", help="use front images only")
    parser.add_argument("--measure", action="store_true", help="show independent measure57 audit")
    args = parser.parse_args()
    rows = [read_case(k, getattr(args,k), args.stride, getattr(args,k+"_q"), args.front)
            for k in TASKS]
    if args.measure:
        os.chdir(ROOT)  # measure57 resolves logs/ and runs/ from project root
        for info, _ in rows:
            info.update(audit="measure57", measured=measured_summary(info))
    page = draw(rows)
    sources = json.dumps([info for info,_ in rows], ensure_ascii=False, allow_nan=False)
    meta = PngImagePlugin.PngInfo()
    meta.add_itxt("sources", sources)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    page.save(OUT, pnginfo=meta)
    with Image.open(OUT) as check:
        check.load()
        require(check.info["sources"] == sources and check.size == page.size, "PNG 复读校验失败")
    print(OUT)
    print(sources)


if __name__ == "__main__":
    main()
