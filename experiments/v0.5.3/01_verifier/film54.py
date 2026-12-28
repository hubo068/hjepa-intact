"""从冻结的测试统计和官方仿真日志生成双案例回放。项目根目录运行 python -B src/film54.py。"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from audit54 import measure
from score51 import _tcp


OUT=Path("runs/v053_report")
METHODS={"Full":"联合微调","Head":"冻结动作网络","BC":"行为克隆","Mean":"均值模板"}
CASES={"late":"晚期移块","early":"早期移块","release":"强制张爪","clean":"无人工干扰"}
STAGES={"settle":"等待落稳","approach":"接近","descend":"下降","align":"对准",
        "close":"闭爪","squeeze":"夹紧","lift":"抬升","check":"保持检查","back":"退回并重定位"}
PRED={"held":"持有","miss":"未抓到","descent":"随手下降","slip":"滑离"}
NAVY, PANEL, DARK="#102638","#1b384d","#0b2031"
MILK, TEAL, AMBER, MUTED="#f7fbfe","#80eed4","#ffd28a","#c6d9e5"
SIZE=(1920,1080)
FPS=6


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def select(scores):
    """在冻结的测试顺序中取首个符合条件的布局，禁止挑选对照组输赢。"""
    rows={r["seed"]:r for r in scores["rows"] if r["label"]=="Full"}
    check(scores["tag"]=="v053" and len(rows)==len(set(scores["ids"]))==40 and
          set(rows)==set(scores["ids"]) and scores["n"]==160,"需要完整的四组配对测试")
    pool=[rows[s] for s in scores["ids"]]
    chosen=[]
    for success in (True,False):
        def desired(r):
            return r["retry"] and not r["first_strict"] and r["final"]==success
        options=[("晚期移块且符合重抓结果",lambda r:desired(r) and r["case"]=="late"),
                 ("强制张爪且符合重抓结果",lambda r:desired(r) and r["case"]=="release"),
                 ("其他条件且符合重抓结果",desired),
                 ("首抓和终点符合条件，未必重抓",lambda r:not r["first_strict"] and r["final"]==success),
                 ("备选强制张爪案例",lambda r:r["case"]=="release"),
                 ("备选未展示案例",lambda r:True)]
        for why,criterion in options:
            pick=next((r for r in pool if criterion(r)),None)
            if pick is not None:
                pool.remove(pick)
                chosen.append((pick,why))
                break
    return chosen


def outcome(r):
    if not r["retry"]:
        return "首抓通过，未重抓" if r["final"] else "首抓未通过，未重抓"
    if r["first_strict"]:
        return "首抓和重抓均通过" if r["final"] else "首抓通过，重抓后未通过"
    return "首抓未通过，重抓挽回" if r["final"] else "首抓未通过，重抓仍未挽回"


def case_title(index,row):
    return f"案例 {index}    {CASES[row['case']]}    /    联合微调组{outcome(row)}"


def target(row):
    color={0:"红块",2:"绿块"}[row["color"]]
    return f"布局 {row['seed']}    /    右臂抓{color}    /    接近 {row['A']} 包"


def sequence(scores,row):
    by_name={s["label"]:s for s in scores["rows"] if s["seed"]==row["seed"]}
    check(set(by_name)==set(METHODS),"配对组不完整")
    for g in METHODS:
        r=by_name[g]
        name=r["run"]
        i,c=r["slot"],r["color"]
        check(name.startswith("v053_test_"+g+"_") and name.replace("_","").isalnum()
              and all(r[k]==row[k] for k in ("slot","color","case","A","first_end","full_steps")),
              "对照组布局或条件不一致")
        root=Path("runs")/name
        for key in ("centers.npy","measured.npy","trace.jsonl"):
            check(digest(root/key)==scores["inputs"][name][key],"统计冻结后原始记录发生变化")
        centers=np.load(root/"centers.npy",allow_pickle=False)[:,i].astype(float)
        measured=np.load(root/"measured.npy",allow_pickle=False)[:,i].astype(float)
        tcp=_tcp(measured[:,7:])
        xyz=centers[:,c]
        with (root/"trace.jsonl").open(encoding="utf8") as stream:
            trace=[(s["stage"],s["events"]) for s in map(json.loads,stream) if s["i"]==i]
        check(len(trace)*5==len(measured)==len(centers)==r["full_steps"] and
              r["steps"]==(r["full_steps"] if r["retry"] else r["first_end"]),"动作时钟不一致")
        atts=sorted((a for a in scores["attempts"] if a["seed"]==r["seed"] and
                     a["label"]==g),key=lambda a:a["attempt"])
        check(len(atts)==1+int(r["retry"]) and atts[0]["end_step"]==r["first_end"] and
              atts[-1]["end_step"]==r["steps"],"计分时点缺失")
        for a in atts:
            measured_score=measure(measured,centers,c,(a["start_step"]-1)//5,a["end_step"]//5)
            check(all(measured_score[k]==a[k] for k in ("strict","stable","wrong","tail_held_steps")),
                  "物理记录与计分不一致")
        check(atts[0]["strict"]==r["first_strict"] and atts[-1]["strict"]==r["final"] and
              r["retry"]==(r["first_pred"]!="held"),"验证器与重抓记录不一致")
        # 第 q 包图像在执行该包指令之前保存，刚好对应已执行的 5*q 步。
        yield dict(root=root,row=r,trace=trace,atts=atts,
                   hand=(tcp[:,2]-xyz[19,2])*1000,rise=(xyz[:,2]-xyz[19,2])*1000,
                   gap=np.linalg.norm(tcp-xyz,axis=1)*1000)


def path(clip,q):
    return clip["root"]/f"{clip['row']['slot']}_{q:03d}_0.jpg"


def info(clip,q):
    r=clip["row"]
    end,first=r["steps"]//5,r["first_end"]//5
    # 停止分支只显示首次计分图，绝不读取填充等待图或使用其观测。
    t=min(q,end)
    step=t*5
    if q>end:
        phase="已结束，未重抓"
    elif q==first:
        phase="首抓计分"
    elif q==end:
        phase="重抓计分"
    elif t==0:
        phase="开始"
    else:
        stage,events=clip["trace"][t-1]
        if stage in ("settle","back"):
            phase=STAGES[stage]
        else:
            phase=("首抓" if t<first else "重抓")+" · "+("强制张爪" if "forced_release" in events else STAGES[stage])
    values=tuple(float(clip[k][step-1]) for k in ("hand","rise","gap")) if step>=20 else (None,)*3
    if t>=end:
        verdict="严格保持通过" if r["final"] else "严格保持未通过"
        if not r["retry"]:
            verdict+=" · 结束"
        color=TEAL if r["final"] else AMBER
    elif t>=first:
        verdict="首抓"+("通过" if r["first_strict"] else "未通过")+" · 已触发重抓"
        color=AMBER
    else:
        verdict="等待首抓计分"
        color=MUTED
    return t, phase, values, verdict, color


def clocks(clips):
    first=clips[0]["row"]["first_end"]//5
    end=max(x["row"]["steps"]//5 for x in clips)
    qs=sorted(set(range(0,end+1,3))|{first,end})
    for k,q in enumerate(qs):
        # 30 控制步每秒，每包 5 步；半速播放时每包占两帧，末点不外推。
        span=(qs[k+1]-q)*(FPS//3) if k+1<len(qs) else 0
        pause=3*FPS if q==end else 2*FPS if q==first else 0
        yield q,span+pause,pause


@lru_cache(None)
def font(n):
    for p in ("/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc","C:/Windows/Fonts/msyh.ttc"):
        if Path(p).is_file():
            return ImageFont.truetype(p,n)
    raise FileNotFoundError("缺少中文字体")


def text(d,x,y,s,n=22,col=MILK,right=False):
    d.text((x,y),s,font=font(n),fill=col,anchor="rm" if right else "lm")


def camera(im,x,y,clip,t,size):
    with Image.open(path(clip,t)) as source:
        frame=ImageOps.pad(source.convert("RGB"),size,method=Image.Resampling.LANCZOS,color=DARK)
    im.paste(frame,(x,y))


def value(mm,signed=True):
    if mm is None:
        return "—"
    return "0" if abs(mm)<.5 else (f"{mm:+.0f}" if signed else f"{mm:.0f}")


def render(index,clips,q):
    im=Image.new("RGB",SIZE,NAVY)
    d=ImageDraw.Draw(im)
    row=clips[0]["row"]
    text(d,28,38,case_title(index,row),34)
    text(d,1890,39,target(row),25,TEAL,True)
    first=row["first_end"]//5
    last=max(x["row"]["steps"]//5 for x in clips)
    clock="计分定格" if q in (first,last) else "半速回放"
    text(d,29,92,f"{clock}     /     包号 q = {q}     /     第 {5*q} 步     /     仿真 {q/6:.2f} 秒",24,MUTED)
    event={"clean":"首抓无人工干扰","early":"第 26 步前水平移动目标 47 毫米",
           "late":f"第 {5*(3+row['A'])+1} 步前水平移动目标 47 毫米",
           "release":f"第 {5*first-19} 至 {5*first} 步强制张爪"}[row["case"]]
    text(d,1890,92,f"{event}    /    按结果选例，不代表总体表现",23,AMBER,True)
    for k,clip in enumerate(clips):
        r=clip["row"]
        t,phase,values,verdict,col=info(clip,q)
        x,y=26+944*(k%2),129+416*(k//2)
        d.rectangle((x,y,x+923,y+403),fill=PANEL)
        d.rectangle((x,y,x+5,y+45),fill=TEAL if k==0 else MUTED)
        text(d,x+18,y+22,METHODS[r["label"]],26,TEAL if k==0 else MILK)
        text(d,x+902,y+22,f"{phase}    /    q = {t}",24,AMBER if q>t else MILK,True)
        camera(im,x,y+46,clip,t,(636,358))
        text(d,x+653,y+77,"实测值  /  毫米",20,MUTED)
        for j,(key,mm) in enumerate(zip(("夹持点高度","目标抬升","两者距离"),values)):
            text(d,x+653,y+127+42*j,key,21,MUTED)
            text(d,x+903,y+127+42*j,value(mm,j<2),26,MILK,True)
        d.line((x+653,y+247,x+903,y+247),fill="#476177",width=2)
        text(d,x+653,y+277,"首抓验证器",19,MUTED)
        text(d,x+653,y+318,PRED[r["first_pred"]] if t>=first else "尚未判定",25)
        text(d,x+653,y+372,verdict,20,col)
    d.rectangle((26,967,1893,972),fill="#42617a")
    d.rectangle((26,967,26+round(1867*q/last),972),fill=TEAL)
    text(d,27,1003,"官方仿真前视图    /    每 3 包取一帧，另取计分帧    /    高度均以第 20 步目标中心为零点    /    距离按三维位置计算    /    数值由物理记录事后计算",21,MUTED)
    text(d,27,1045,"严格保持要求最后 25 步均抬高至少 20 毫米、距夹持点不超过 40 毫米，且无稳定错抓或多抓。未重抓的画面停在首抓终点，等待时间不计分。",21,MUTED)
    return im


def poster(groups):
    im=Image.new("RGB",(1920,1180),NAVY)
    d=ImageDraw.Draw(im)
    text(d,26,43,"同一布局下，四种方法能否保持抓取？",38)
    text(d,1894,44,"官方仿真    /    按联合微调组的结果选例，不代表总体表现",25,AMBER,True)
    for j,clips in enumerate(groups):
        row=clips[0]["row"]
        y=104+508*j
        text(d,26,y+20,case_title(j+1,row),29,TEAL)
        text(d,1894,y+20,target(row),24,MUTED,True)
        for k,clip in enumerate(clips):
            r=clip["row"]
            t=r["steps"]//5
            x=26+470*k
            d.rectangle((x,y+60,x+456,y+476),fill=PANEL)
            text(d,x+14,y+85,METHODS[r["label"]],25,TEAL if k==0 else MILK)
            text(d,x+444,y+85,f"{'重抓' if r['retry'] else '首抓'}终点    q = {t}",21,MUTED,True)
            camera(im,x,y+110,clip,t,(456,256))
            text(d,x+14,y+396,outcome(r),22,TEAL if r["final"] else AMBER)
            _,_,(_,rise,gap),_,_=info(clip,t)
            text(d,x+14,y+445,f"目标抬升 {value(rise)} 毫米    /    距夹持点 {value(gap,False)} 毫米",20,MUTED)
    text(d,26,1143,"各图取该组实际计分终点，未重抓时取首抓终点。通过要求最后 25 步均抬高至少 20 毫米、距夹持点不超过 40 毫米，且无稳定错抓或多抓。",22,MUTED)
    return im


def metadata(group,why,index,offset):
    row=group[0]["row"]
    frames=[]
    cursor=offset
    for q,n,pause in clocks(group):
        record={}
        for clip in group:
            t,phase,(hand,rise,gap),verdict,_=info(clip,q)
            image=path(clip,t)
            record[METHODS[clip["row"]["label"]]]={"包号":t,"已结束定格":q>t,"阶段":phase,
              "状态":verdict,"夹持点高度毫米":hand,"目标抬升毫米":rise,"距离毫米":gap,
              "原图":image.as_posix(),"图像摘要":digest(image)}
        frames.append({"起始帧":cursor,"持续帧数":n,"计分额外定格帧数":pause,
                       "包号":q,"仿真秒":q/6,"分组":record})
        cursor+=n
    results={}
    for clip in group:
        r=clip["row"]
        results[METHODS[r["label"]]]={"记录":r["run"],"槽位":r["slot"],"结果":outcome(r),
              "首抓判定":PRED[r["first_pred"]],"首抓严格通过":r["first_strict"],
              "重抓":r["retry"],"最终严格通过":r["final"],"最终计分步":r["steps"]}
    return {"标题":case_title(index,row),"选取理由":why,"布局":row["seed"],"目标":target(row),
            "起始秒":offset/FPS,"结束秒":cursor/FPS,"结果":results,"画面":frames},cursor


def main():
    import imageio_ffmpeg as ff
    src=OUT/"scores.json"
    scores=json.loads(src.read_text(encoding="utf8"))
    chosen=select(scores)
    groups=[list(sequence(scores,r)) for r,_ in chosen]
    meta={"统计摘要":digest(src),"选择规则":"只依据联合微调组，依次选首抓失败后挽回与未挽回的案例。各段优先晚期移块，其次强制张爪。在同等条件中按冻结测试顺序取首个不同布局。案例不能代表整体。",
          "时钟":"每秒 30 个控制步，每包 5 步。半速回放，另在计分点定格。包号与视频帧均从 0 开始。",
          "高度基准":"第 20 步的目标中心。未落稳时不显示。各组计分结束后只展示其终点图。",
          "每秒帧数":FPS,"案例":[]}
    frames=0
    for index,(group,(_,why)) in enumerate(zip(groups,chosen),1):
        part,frames=metadata(group,why,index,frames)
        meta["案例"].append(part)
    poster(groups).save(OUT/"cases.png")
    movie=OUT/"cases.mp4"
    enc=ff.write_frames(str(movie),SIZE,fps=FPS,codec="libx264",pix_fmt_in="rgb24",
         pix_fmt_out="yuv420p",quality=8,macro_block_size=2,
         output_params=["-threads","2","-movflags","+faststart"])
    enc.send(None)
    try:
        for index,group in enumerate(groups,1):
            print(case_title(index,group[0]["row"]),target(group[0]["row"]),flush=True)
            for q,n,_ in clocks(group):
                data=render(index,group,q).tobytes()
                for _ in range(n):
                    enc.send(data)
    finally:
        enc.close()
    count,duration=ff.count_frames_and_secs(str(movie))
    check(count==frames,"视频帧数与时钟不一致")
    meta.update(总帧数=frames,总时长秒=frames/FPS,视频摘要=digest(movie))
    (OUT/"cases.json").write_text(json.dumps(meta,ensure_ascii=False,indent=1,allow_nan=False)+"\n",encoding="utf8")
    print("回放已生成",movie,frames,"帧",duration,"秒")


if __name__=="__main__":
    main()
