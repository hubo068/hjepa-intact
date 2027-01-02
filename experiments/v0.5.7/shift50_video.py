"""Export the frame-50 perturbation from v057_shift50.zip using the original camera encoder.

Run python -B -m experiments shift50_video.py from the project root. No simulator needed.
"""
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

import shift_video as original
from shift50_record import EVENT, KEY, SCHEDULE
from shift_video import (ACCENTS, BG, BOTTOM, CORAL, GAP, JOBS, LIGHT, NOTES, TITLES, TOP,
                         canvas_size, decoded, font, frames, h, require, source, verified)


RUN, STEP = KEY, EVENT["step"]
ARCHIVE = RUN+".zip"
PAIR, QA = "V057_shift50.mp4", "V057_shift50.json"
CLIPS = {v:"V057_shift50_"+v+".mp4" for v in JOBS}
PLAYER = "play_shift50.html"


def audit(z):
    """Bind the independent score to both recordings and the accepted task."""
    state = json.loads(z.read("state.json"))
    stamp = sha256(z.read("plan.json")).hexdigest()
    require(state["status"] == "done" and state["run_id"] == RUN and state["plan_sha256"] == stamp
            and state["events_sha256"] == sha256(z.read("events.json")).hexdigest()
            and set(state["accepted"]) == {"unit","pilot","fit","c","r12","verify"}, "Unsealed run")
    for stage in ("c","r12","verify"):
        record = state["accepted"][stage]
        folder = f"attempts/{stage}/1/"
        receipt = json.loads(z.read(folder+"receipt.json"))
        require(receipt["attempt"] == record["path"] == folder[:-1] and receipt["plan"] == stamp
                and receipt["result"] == "accepted" and receipt["hashes"] == record["hashes"],
                "Recording receipt "+stage)
    entry = state["accepted"]["verify"]
    data = json.loads(verified(z,entry["path"]+"/out/",entry["hashes"],"result.json"))
    require(data["stage"] == "verify" and data["plan"] == stamp and set(data["result"]) == set(JOBS),
            "Score receipt")
    return data["result"]


def metadata(z):
    reports = audit(z)
    require(json.loads(z.read("plan.json"))["plan"]["campaign"]["schedule"] == SCHEDULE,
            "Frozen schedule")
    # Match the same policy, clock, layout, event, camera and inventory rules as the first pair.
    with patch.multiple(original,RUN=RUN,STEP=STEP):
        meta = original.metadata(z)
    measurements = {}
    for variant,report in reports.items():
        folder, hashes = source(z,variant)
        cfg = json.loads(verified(z,folder,hashes,"config.json"))
        event = json.loads(verified(z,folder,hashes,"shift.json"))
        written = np.subtract(event["requested"],event["before"])
        d = report["disturbance"]
        if variant == "C":
            check = json.loads(verified(z,folder,hashes,"trace.jsonl").splitlines()[7])
            require(check["q"]*5 == 35 and check["meta"]["recheck"] == d["red_recheck_at_35"]
                    and d["red_recheck_at_35"]["color"] == 0, "Frame 35 recheck")
        require(np.allclose(written,meta["delta_m"]+[0.]*4,rtol=0,atol=1.e-7)
                and np.allclose(d["command_mm"],written[:3]*1000,rtol=0,atol=1.e-4),
                "Pose command "+variant)
        with np.load(BytesIO(verified(z,folder,hashes,"state.npz")),allow_pickle=False) as data:
            block = data["objects"][:,0,cfg["objects"].index(event["name"])]
        jump = (block[STEP-1,:3]-block[STEP-2,:3])*1000
        within = bool(np.allclose(jump,np.array(meta["delta_m"])*1000,rtol=0,atol=.2))
        require(len(block) == h.TOTAL and np.isfinite(jump).all()
                and np.allclose(event["before"],block[STEP-2,:7],rtol=0,atol=1.e-6)
                and np.allclose(jump,d["jump_mm"],rtol=0,atol=1.e-4)
                and d["post_step_tolerance_mm"] == .2 and d["post_step_within_tolerance"] is within,
                "Post-step measurement "+variant)
        measurements[variant] = {k:d[k] for k in ("jump_mm","command_mm","post_step_tolerance_mm",
                                                 "post_step_within_tolerance")}
    require(np.allclose(measurements["C"]["jump_mm"],measurements["R12"]["jump_mm"],rtol=0,atol=.2),
            "Unequal measured displacements")
    return dict(meta,measurements=measurements,
                verify_sha256=sha256(z.read("attempts/verify/1/out/result.json")).hexdigest())


def caption(meta):
    a,b = [f'{meta["measurements"][v]["jump_mm"][1]:.2f}' for v in JOBS]
    measured = a if a == b else f"C {a} / R12 {b}"
    return f'第 {meta["step"]} 帧移位 · 指令 {meta["delta_m"][1]*1000:g} mm · 步末 {measured} mm'


def footer(step,small,bold,measured=None,*,label):
    """The two ticks mark the planned recheck and the actual injection boundary."""
    width = canvas_size()[0]
    image = Image.new("RGB",(width,BOTTOM),BG)
    draw = ImageDraw.Draw(image)
    mid = width//2
    draw.rectangle((0,0,width,7),fill="#425370")
    draw.rectangle((0,0,round((width-1)*step/h.TOTAL),7),fill=ACCENTS[0])
    for t,color in ((35,ACCENTS[0]),(STEP,CORAL)):
        x = round((width-1)*t/h.TOTAL)
        draw.polygon([(x-11,0),(x+11,0),(x,18)],fill=color)
    draw.text((28,48),f"仿真步   {step:03d} / {h.TOTAL}",LIGHT,small,anchor="lm")
    draw.text((width-28,48),f"{step/h.FPS:.2f} 秒    ·    {h.FPS} 帧/秒",LIGHT,small,anchor="rm")
    face = bold if draw.textlength(label,bold) < mid-275 else font(28,True)
    require(draw.textlength(label,face) < mid-275, "Displacement caption overflow")
    draw.text((mid+80,48),label,LIGHT,face,anchor="rm")
    tag = {35:"C 复查",STEP:"红块移位"}.get(step)
    status = tag or (f"移位前   {STEP-step} 帧" if step < STEP else f"移位后   {step-STEP} 帧")
    accent = ACCENTS[0] if step == 35 else CORAL
    draw.rounded_rectangle((mid+110,20,mid+455,76),12,fill=accent if tag else "#392937")
    draw.text((mid+282,48),status,BG if tag else accent,bold,anchor="mm")
    return np.asarray(image)[:,:,::-1]


def player(label):
    page = original.PLAYER.replace("V057_shift","V057_shift50")
    page = page.replace("红块平移 3 厘米",f"第 {STEP} 帧移位").replace("第 __STEP__ 步前平移 3 厘米",label)
    page = page.replace("慢放红块抓取","从第 35 帧慢放")
    return page.replace("__STEP__",str(STEP)).replace("__COUNT__",str(h.TOTAL)).replace("__FPS__",str(h.FPS))


def export(base):
    paths = [base/name for name in (PAIR,*CLIPS.values())]
    receipt = base/QA
    with ZipFile(base/ARCHIVE) as z, TemporaryDirectory(dir=base) as temp:
        meta = metadata(z)
        label = caption(meta)
        count = sum(p.exists() for p in paths)
        require(count in (0,3), "Partial video export")
        candidates = paths if count else [Path(temp)/p.name for p in paths]
        # Scope the clock and caption to this encode/decode pair. Leave the original exporter intact.
        strip = partial(footer,label=label)
        with patch.multiple(original,RUN=RUN,STEP=STEP,footer=strip):
            if not count:
                original.encode(z,candidates)
            evidence = original.verify(z,candidates)
        small,bold = font(31),font(33,True)
        for i,screen in enumerate(decoded(candidates[0],canvas_size()),1):
            if i in (35,STEP-1,STEP,STEP+1):
                require(h.mae(screen[-BOTTOM:],strip(i,small,bold).copy()) < 5., "Caption at "+str(i))
            if i == STEP+1:
                break
        result = dict(meta,**evidence,titles=list(TITLES),notes=list(NOTES),caption=label)
        if receipt.exists():
            require(json.loads(receipt.read_text(encoding="utf8")) == result, "Movie receipt mismatch")
        if not count:
            for src,dst in zip(candidates,paths,strict=True):
                src.rename(dst)
        if not receipt.exists():
            with receipt.open("x",encoding="utf8") as f:
                json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    (base/PLAYER).write_text(player(label),encoding="utf8")
    return result


if __name__ == "__main__":
    print(json.dumps({k:v for k,v in export(h.BASE).items() if k!="per_step_mae"}))
