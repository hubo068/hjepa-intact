"""Render V0.5.3 supplementary development traces, offline only.

At the A10 project root, run python -B src/film55.py after audit55.py --split dev.
No test scene, model, evaluation input or external footage is opened.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import math

import numpy as np
from PIL import Image, ImageOps, ImageFont, ImageDraw
from score51 import _tcp
from audit54 import measure
from audit55 import loss_metrics

OUT = Path("runs/v53b_dev_report")
SIZE, FPS = (1920, 1080), 6
BG, PANEL, GRID = "#0c1c2b", "#152e42", "#315066"
WHITE, MUTE, CYAN, GOLD, CORAL = "#f4f8fa", "#b7d1e0", "#64ebd1", "#ffcd73", "#ff927c"
CLASS = {"held":"持有", "miss":"抓空", "descent":"随手下降", "slip":"手物分离"}
ACT = {"accept":"接受并结束", "lift":"保持闭爪再抬升", "relocate":"回位定位后重抓", "search":"抬手搜索后重抓"}
STAGE = {"settle":"等待落稳", "approach":"接近", "descend":"下降", "align":"对准",
         "close":"闭爪", "squeeze":"夹紧", "lift":"抬升", "check":"保持", "carry":"搬运"}
KIND = {"clean":"无抓取偏置", "offset":"水平偏置", "high":"偏高抓取", "edge":"边缘抓取",
        "low":"搬运末段受控下降", "late":"接近末段移动目标"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def select(data):
    """First match in the audited file, without layout repeats or fabricated cases."""
    rows = data["rows"]
    check(rows and all(r["label"] == "Develop" and r["subset"] in ("train", "val")
                       for r in rows), "仅支持开发集")
    used = set()
    choices = []
    requests = [
        [("未主动张爪的滑落", lambda r: r["strict_drop"]),
         ("未主动张爪的分离", lambda r: r["unforced_loss"]),
         ("手物分离", lambda r: r["first_slip"] and r["case"] != "low")],
        [("受控下降", lambda r: r["case"] == "low" and r["first_descent"]),
         ("受控下降指令", lambda r: r["case"] == "low")],
        [("恢复后通过", lambda r: r["rescued"])],
        [("最终未通过", lambda r: not r["final"])],
    ]
    for order, options in enumerate(requests, 1):
        for title, predicate in options:
            pick = next((r for r in rows if r["seed"] not in used and predicate(r)), None)
            if pick is not None:
                choices.append((order, title, pick))
                used.add(pick["seed"])
                break
    if not choices:
        choices.append((0, "搬运过程", rows[0]))
    return choices


def jpg(c, q, camera):
    return c["root"]/f"{c['r']['slot']}_{q:03d}_{camera}.jpg"


def load_case(data, order, title, r):
    run, i, col = r["run"], r["slot"], r["color"]
    check(run.startswith("v53b_dev_") and run.replace("_", "").isalnum()
          and 0 <= i < 10 and col in (0, 2), "开发记录路径或目标有误")
    root = Path("runs")/run
    attempts = sorted((a for a in data["attempts"] if a["run"] == run and a["slot"] == i),
                      key=lambda a:a["attempt"])
    first, final = r["first_end"], r["steps"]
    check(len(attempts) == 1 + int(r["action"] != "accept") and
          attempts[0]["end_step"] == first and attempts[-1]["end_step"] == final and
          first == 5*(4+r["A"]+26) and first <= final and final % 5 == 0,
          "判断时间或动作分支不一致")
    check(r["first_strict"] == attempts[0]["strict"] and r["final"] == attempts[-1]["strict"] and
          r["carry"] == attempts[-1]["carry"] and r["first_pred"] == attempts[0]["pred"] and
          r["first_truth"] == attempts[0]["truth"], "案例和计分记录不一致")
    with (root/"trace.jsonl").open(encoding="utf8") as f:
        tr = [t for t in map(json.loads,f) if t["i"] == i]
    m = np.load(root/"measured.npy", allow_pickle=False)[:, i].astype(float)
    objs = np.load(root/"centers.npy", allow_pickle=False)[:, i].astype(float)
    check(len(m) == len(objs) == 5*len(tr) >= final and
          all(t["q"] == k and t["color"] == col for k,t in enumerate(tr)),
          "控制记录与物理步不一致")
    sent = np.asarray([t["sent"] for t in tr],float).reshape(-1,14)
    np.testing.assert_allclose([t["obs"] for t in tr[1:final//5]],
                               m[4:final-1:5], atol=1.e-5, rtol=0)
    hand, obj = _tcp(m[:,7:]), objs[:,col]
    transits, events = [], []
    for a in attempts:
        check(all(r[k] == a[k] for k in ("seed","color","action","case","A","subset")),
              "案例属于不同条件")
        b,e = (a["start_step"]-1)//5, a["end_step"]//5
        stats = measure(m, objs, col, b, e)
        check(all(stats[key] == a[key] for key in ("tail_held_steps","stable","strict","wrong","multi"))
              and stats["proxy"] == a["truth"], "持有判据复算失败")
        loss = loss_metrics(m, objs, col, sent, b, e)
        for key in ("strict_drop","unforced_loss"):
            check(a[key] == (r["case"] != "low" and loss[key]), "滑落标记复算失败")
        if a["unforced_loss"]:
            check(loss["separation_step"] == a["separation_step"], "分离时点有误")
            events.append((a["separation_step"], "滑落" if a["strict_drop"] else "分离"))
        if a["path_mm"] is not None:
            start = e - 10
            check(all(t["stage"] == "carry" for t in tr[start:e]), "搬运区间异常")
            transits.append((start*5,e*5))
            travel = np.linalg.norm(np.diff(hand[start*5-1:e*5,:2],axis=0),axis=1).sum()*1000
            check(abs(travel-a["path_mm"]) < .01, "搬运行程复算失败")
        if a["rechecked"]:
            for t in tr[b:e]:
                if "visual_recheck" in t.get("events",[]):
                    events.append((5*t["q"],"目标更新"))
    h, z = (hand[:final,2] - obj[19,2])*1000, (obj[:final,2]-obj[19,2])*1000
    gap = np.linalg.norm(hand[:final]-obj[:final],axis=1)*1000
    clip = dict(root=root, r=r, atts=attempts, title=title, order=order, trace=tr, events=sorted(events),
                h=h,z=z,gap=gap, hand=hand, obj=obj, transits=transits, end=final//5, first=first//5)
    check(all(jpg(clip,q,v).is_file() for q in range(clip["end"]+1) for v in (0,2)),
          "开发集逐包相机图像不完整，不能用临近画面填补")
    return clip


def phase(c,q):
    """Stage of the command that produced this observation, never the next packet."""
    if not q:return "初始位置"
    f,r=c["first"],c["r"]
    if q == f:return "首抓计分"
    if q == c["end"]:return "恢复后计分"
    if q > f:
        if r["action"]=="lift":return "重新抬升" if q-f<=4 else "抬升后保持"
        if q<=f+14:
            if q<=f+2:return "张爪"
            if q<=f+4 and r["action"]=="search":return "抬手清空视野"
            return "回位" if q<=f+9 else "重新观察"
    stage=c["trace"][q-1]["stage"]
    if stage=="carry" and r["case"]=="low" and f-6<q<=f-2:return "受控下降"
    if stage=="settle":return STAGE[stage]
    return ("首抓" if q<=f else "重抓")+" · "+STAGE[stage]


def condition(r):
    s=KIND[r["case"]]
    if any(r[k] for k in ("x_mm","y_mm","z_mm")):
        s+=f"    水平 {math.hypot(r['x_mm'],r['y_mm']):.0f} 毫米    竖直 {r['z_mm']:+g} 毫米"
    return s


def aim(r):
    return ("红块" if r["color"]==0 else "绿块")+f"    /    接近 {r['A']*5} 步"


def result(r):
    if r["rescued"]:return "恢复后通过"
    if r["lost"]:return "恢复后未通过"
    if r["final"]:return "最终通过"
    return "最终未通过"


def clocks(c):
    # q at integer control packet boundaries. No interpolation or padding.
    freeze={(step+4)//5 for step,ev in c["events"] if ev in ("滑落","分离")}
    for q in range(c["end"]+1):
        hold=2*FPS if q==c["end"] else FPS if q==c["first"] or q in freeze else 0
        yield q,int(q<c["end"])+hold


@lru_cache(None)
def font(n):
    for path in ("/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc","C:/Windows/Fonts/msyh.ttc"):
        if Path(path).is_file():return ImageFont.truetype(path,n)
    raise FileNotFoundError("需安装中文字体")


def txt(d,x,y,s,n=23,color=WHITE,anchor="lm",width=None):
    while width and n>15 and d.textlength(s,font=font(n))>width:n-=1
    d.text((round(x),round(y)),s,font=font(n),fill=color,anchor=anchor)


def box(d,x,y,w,h,color=PANEL):
    d.rectangle((x,y,x+w-1,y+h-1),fill=color)


def rgb(c,q,v=0):
    with Image.open(jpg(c,q,v)) as src:return src.convert("RGB")


def place(img,src,x,y,w,h):
    frame=ImageOps.pad(src,(w,h),method=Image.Resampling.LANCZOS,color=BG)
    img.paste(frame,(x,y))


def closeup(front,hand):
    # Crop around the measured gripper, without using the target's physical position.
    x,y,z=hand-[-.23765,-.25918,.287]
    f=686.209386/max(.1,.57357379*x-.8191539*z)
    u=(640-f*y)*front.width/1280
    v=(360-f*(.8191539*x+.57357379*z))*front.height/720
    w=min(front.width,int(front.height*1.5),round(.28*f*front.width/1280))
    h=round(w/1.5)
    left=max(0,min(front.width-w,round(u-w/2)))
    top=max(0,min(front.height-h,round(v-h/2)))
    return front.crop((left,top,left+w,top+h))


def line(d,points,color,width=3,dot=False):
    if len(points)>1:d.line(points,fill=color,width=width,joint="curve")
    if points and dot:
        x,y=points[-1]
        d.ellipse((x-5,y-5,x+5,y+5),fill=color)


def timeline(d,c,q,x,y,w,h,mini=False):
    """Draw only measured data up to q, at 30 Hz. Use shared axes for both tips."""
    end,now=c["r"]["steps"],q*5
    top=max(c["h"][19:].max(),c["z"][19:].max(),80)
    ceiling=math.ceil((top+8)/40)*40
    floor=min(-20,math.floor(min(c["z"][19:].min(),c["h"][19:].min())/20)*20)
    def X(k):return x+round((k-20)/(end-20)*w)
    def Y(mm):return y+round((ceiling-mm)/(ceiling-floor)*h)
    for s,e in c["transits"]:
        if now>s:
            d.rectangle((X(s),y,X(min(e,now)),y+h),fill="#21465a")
    for mm in (ceiling,0):
        d.line((x,Y(mm),x+w,Y(mm)),fill=GRID,width=2)
        txt(d,x-10,Y(mm),str(mm),15 if mini else 18,MUTE,"rm")
    for k in range(x,x+w-8,14):d.line((k,Y(20),k+7,Y(20)),fill="#7296aa",width=1)
    if not mini and Y(0)-Y(20)>16:txt(d,x-10,Y(20),"20",17,MUTE,"rm")
    for k in np.linspace(20,end,3 if mini else 6):
        xpos=X(k)
        txt(d,xpos,y+h+17,f"{k/30:.1f}s",15 if mini else 18,MUTE,"mm")
    for arr,color in [(c["h"],CYAN),(c["z"],GOLD)]:
        points=[(X(k),Y(arr[k-1])) for k in range(20,now+1)]
        line(d,points,color,3,not mini)
    first=c["r"]["first_end"]
    if now>=first and first<end:
        col=MUTE
        d.line((X(first),y,X(first),y+h),fill=col,width=1)
        if not mini:txt(d,X(first)+9,y+14,"决策",17,col)
    for k,ev in c["events"]:
        if now>=k and ev in ("滑落","分离"):
            d.line((X(k),y,X(k),y+h),fill=CORAL,width=2)
            if not mini:txt(d,X(k)-9,y+14,ev,18,CORAL,"rm")


def map_view(d,c,q):
    box(d,1442,704,442,298)
    r=c["r"]
    now=q*5
    active=[(b,e) for b,e in c["transits"] if b<=now]
    label="首抓" if len(active)<=1 else "重抓"
    txt(d,1466,734,label+"搬运轨迹",24)
    txt(d,1860,734,"俯视",21,MUTE,"rm")
    if not active:
        txt(d,1663,853,"尚未进入搬运阶段",21,MUTE,"mm")
        return
    b,e=active[-1]
    pts=[c[k][b-1:min(e,now),:2]*1000 for k in ("hand","obj")]
    both=np.vstack([c[k][b-1:e,:2]*1000 for k in ("hand","obj")])
    center=(both.min(0)+both.max(0))/2
    scale=min(360/max(np.ptp(both[:,1]),145),151/max(np.ptp(both[:,0]),95))
    def project(p):return 1663-round((p[1]-center[1])*scale),850-round((p[0]-center[0])*scale)
    for arr,color in zip(pts,[CYAN,GOLD]):
        path=[project(p) for p in arr]
        a,b0=path[0]
        d.ellipse((a-4,b0-4,a+4,b0+4),outline=color,width=2)
        line(d,path,color,3,True)
    dist=np.linalg.norm(np.diff(pts[0],axis=0),axis=1).sum()
    caption="夹持点水平行程"
    txt(d,1466,969,caption,20,MUTE)
    txt(d,1860,969,f"{dist:.1f} 毫米",23,CYAN,"rm")


def frame(c,index,q):
    im=Image.new("RGB",SIZE,BG)
    d=ImageDraw.Draw(im)
    r=c["r"]
    first=q>=c["first"]
    ended=q==c["end"]
    step=q*5
    t=step-1
    box(d,36,30,66,53,CYAN)
    txt(d,69,56,f"{index:02d}",31,BG,"mm")
    txt(d,122,54,c["title"],36)
    txt(d,36,103,"官方仿真    /    开发集    /    "+condition(r),22,MUTE)
    txt(d,1884,48,f"布局 {r['seed']}    /    右臂抓{aim(r)}",26,WHITE,"rm")
    pause=ended or q==c["first"] or any((s+4)//5==q and name in ("分离","滑落") for s,name in c["events"])
    clock="定格" if pause else "回放"
    txt(d,1884,96,f"{clock}    /    仿真 {step/30:.2f} 秒    /    第 {step} 步",22,MUTE,"rm")
    front=rgb(c,q)
    place(im,front,36,124,996,560)
    box(d,36,124,122,42,BG)
    txt(d,52,145,"前视相机",21)
    box(d,1052,124,370,270)
    box(d,1052,414,370,270)
    place(im,rgb(c,q,2),1052,162,370,232)
    txt(d,1067,144,"右腕相机",21)
    txt(d,1067,432,"前视局部    /    夹持点附近",20)
    if step:
        place(im,closeup(front,c["hand"][t]),1052,452,370,232)
    else:
        txt(d,1237,569,"等待首步实测位置",20,MUTE,"mm")
    box(d,1442,124,442,560)
    txt(d,1466,157,"当前阶段",22,MUTE)
    txt(d,1466,204,phase(c,q),31,CYAN)
    d.line((1466,244,1860,244),fill=GRID,width=2)
    txt(d,1466,280,"首抓结束时",23)
    for k,(label,a) in enumerate([("验证器判断",r["first_pred"]),("事后物理标签",r["first_truth"])]):
        txt(d,1466,327+k*43,label,21,MUTE)
        color=GOLD if first and not r["first_correct"] else WHITE
        txt(d,1860,327+k*43,CLASS[a] if first else "待判断",23,color if first else MUTE,"rm")
    txt(d,1466,420,"规则选择",21,MUTE)
    txt(d,1860,420,ACT[r["action"]] if first else "待决策",24,CYAN if first else MUTE,"rm")
    d.line((1466,458,1860,458),fill=GRID,width=2)
    txt(d,1466,493,"末段连续保持",22,MUTE)
    txt(d,1860,493,result(r) if ended else "待计分",26,(CYAN if r["final"] else CORAL) if ended else MUTE,"rm")
    tail=c["atts"][-1]["tail_held_steps"]
    txt(d,1466,541,"最后 25 步达标数",20,MUTE)
    txt(d,1860,541,f"{tail} / 25" if ended else "—",23,WHITE,"rm")
    txt(d,1466,587,"目标水平位移",20,MUTE)
    txt(d,1860,587,f"{r['xy_mm']:.1f} 毫米" if ended else "—",23,WHITE,"rm")
    txt(d,1466,633,"搬运附加指标",20,MUTE)
    txt(d,1860,633,("通过" if r["carry"] else "未通过") if ended else "待计分",23,WHITE,"rm")

    box(d,36,704,1386,298)
    txt(d,58,736,"相对高度    /    毫米",23)
    for x,label,col,k in [(332,"夹持点",CYAN,"h"),(577,"积木",GOLD,"z"),(792,"三维间距",WHITE,"gap")]:
        val=f"{c[k][t]:.1f}" if step>=20 else "—"
        txt(d,x,736,f"{label}   {val}",22,col)
    txt(d,1392,736,"阴影为搬运阶段",19,MUTE,"rm")
    timeline(d,c,q,114,783,1260,171)
    map_view(d,c,q)
    txt(d,36,1042,"开发阶段按验证器类别选择固定恢复动作。连续保持要求最后 25 步均抬高至少 20 毫米、手物间距不超过 40 毫米且无稳定错抓。搬运还要求水平位移至少 60 毫米。",21,MUTE,width=1848)
    return im


def stills(c):
    # Always use three distinct actual observations, including the final one.
    f,e=c["first"],c["end"]
    if f==e:return [(f-22,"闭爪前"),(f-10,"搬运开始"),(f,"最终计分")]
    return [(f-10,"首抓搬运开始"),(f,"首抓计分"),(e,"恢复后计分")]


def poster(cases):
    hi=200+len(cases)*294
    im=Image.new("RGB",(1920,hi),BG)
    d=ImageDraw.Draw(im)
    txt(d,36,54,"搬运之后，机械臂怎样恢复？",38)
    txt(d,1884,50,"官方仿真    /    开发集案例    /    规则选择恢复动作",24,MUTE,"rm")
    txt(d,36,103,"画面来自实际仿真记录。曲线以落稳时的积木中心为零点，阴影标出搬运阶段。",21,MUTE)
    txt(d,1440,101,"夹持点高度",21,CYAN)
    txt(d,1612,101,"积木高度",21,GOLD)
    txt(d,1884,101,"毫米",21,MUTE,"rm")
    for j,c in enumerate(cases):
        y=136+j*294
        r=c["r"]
        box(d,36,y,1848,276)
        txt(d,55,y+34,f"{j+1:02}    {c['title']}",27,WHITE,width=318)
        txt(d,55,y+82,f"布局 {r['seed']}",20,MUTE)
        txt(d,55,y+121,aim(r),20,MUTE)
        txt(d,55,y+162,condition(r),20,GOLD,width=312)
        txt(d,55,y+207,ACT[r['action']],22)
        txt(d,55,y+248,result(r),22,CYAN if r["final"] else CORAL)
        for k,(q,name) in enumerate(stills(c)):
            x=390+347*k
            front=rgb(c,q)
            place(im,closeup(front,c["hand"][5*q-1]),x,y+14,332,214)
            txt(d,x+5,y+250,name,19)
            txt(d,x+322,y+250,f"第 {5*q} 步",17,MUTE,"rm")
        info=f"首抓判为{CLASS[r['first_pred']]}，物理标签为{CLASS[r['first_truth']]}"
        txt(d,1446,y+32,info,20,WHITE if r["first_correct"] else GOLD,width=411)
        timeline(d,c,c["end"],1488,y+70,358,116,True)
        txt(d,1446,y+248,f"末段达标 {c['atts'][-1]['tail_held_steps']}/25 步    /    水平位移 {r['xy_mm']:.0f} 毫米",20,MUTE,width=413)
    txt(d,36,hi-36,"按事件选例，不代表总体成功率。未主动张爪的滑落也可能由预设抓取偏置诱发。手物距离与高度用于事后核验，无法直接测量夹持力。",21,MUTE)
    return im


def index_case(c,start):
    entry={"selection_priority":c["order"],"title":c["title"],"episode":c["r"],"attempts":c["atts"],
           "events":c["events"],"transit_steps":c["transits"],"start_s":start/FPS,
           "poster":stills(c),"frames":[],"inputs":{k:sha(c["root"]/k) for k in
                       ("trace.jsonl","measured.npy","centers.npy")}}
    for q,n in clocks(c):
        images=[jpg(c,q,cam) for cam in (0,2)]
        values={key:float(c[key][q*5-1]) if q>=4 else None for key in ("h","z","gap")}
        entry["frames"].append(dict(packet=q,step=q*5,sim_s=q/6,movie_frame=start,
                                    repeat=n,phase=phase(c,q),mm=values,
                                    images={p.as_posix():sha(p) for p in images}))
        start+=n
    entry["end_s"]=start/FPS
    return entry,start


def main():
    import imageio_ffmpeg as ff
    src=OUT/"scores.json"
    data=json.loads(src.read_text(encoding="utf8"))
    choices=select(data)
    cases=[load_case(data,*choice) for choice in choices]
    meta=dict(scores_sha256=sha(src),fps=FPS,size=SIZE,
              selection="开发集按记录顺序分别取首个严格滑落、受控下降、恢复成功和最终失败，布局去重。缺少严格滑落时依次查找非主动张爪分离、非受控下降的末步分离。缺少相应结果则跳过。受控下降优先选物理标签符合者。",
              policy="Develop 组按验证器判断选择固定分支。按事件选例，不能代表学习式恢复效果、总体成功率或真机表现。",
              clock="每包 5 步，每秒 30 步。照片 q 对应执行完第 5q 步。首抓决策和分离额外定格 1 秒，最终计分定格 2 秒。视频帧号从 0 开始。",
              units="h 和 z 分别是夹持点、积木中心相对第 20 步积木中心的高度，gap 是三维间距，均为毫米。搬运图由上方观察，对应段起点为空心圆。",
              rule="连续保持需末 25 步抬高至少 20 毫米、距手不超过 40 毫米，且未稳定错抓。搬运需另外满足积木相对尝试起点平移至少 60 毫米。原地再抬升沿用首抓起点。",
              cases=[])
    count=0
    for c in cases:
        entry,count=index_case(c,count)
        meta["cases"].append(entry)
    image,movie,index=[OUT/("cases."+ext) for ext in ("png","mp4","json")]
    poster(cases).save(image)
    enc=ff.write_frames(str(movie),SIZE,fps=FPS,codec="libx264",
                        pix_fmt_in="rgb24",pix_fmt_out="yuv420p",quality=8,
                        macro_block_size=2,output_params=["-threads","2","-movflags","+faststart"])
    enc.send(None)
    try:
        for j,c in enumerate(cases,1):
            print(j,c["r"]["seed"],c["title"],c["r"]["action"],result(c["r"]),flush=True)
            for q,n in clocks(c):
                value=frame(c,j,q).tobytes()
                for _ in range(n):enc.send(value)
    finally:
        enc.close()
    actual,duration=ff.count_frames_and_secs(str(movie))
    check(count==actual,"回放帧数与元数据不一致")
    meta.update(frame_count=count,seconds=count/FPS,mp4_sha256=sha(movie),png_sha256=sha(image))
    index.write_text(json.dumps(meta,ensure_ascii=False,allow_nan=False,indent=1)+"\n",encoding="utf8")
    print(movie,count,"frames",duration,"s",flush=True)


if __name__=="__main__":main()
