"""Static V0.5.3 supplement comparison. Run python -B src/film56.py at project root.

Only stage=test runs in logs/v53d_plan.json participate. No training data or
rendered substitutes. The recorded votes are read from the checkpoint BEFORE
the three alternative recoveries. This file never calls a learned policy.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

from score51 import _tcp
from audit54 import measure
from value56 import ACTIONS,steps,utility,choose

PLAN=Path("logs/v53d_plan.json")
OUT=Path("runs/v53d_report")
SD=601
ALL=("first",)+ACTIONS
NAMES={"first":"首抓与搬运","accept":"直接结束","lift":"原位复抬","relocate":"回位重抓","search":"扩大搜索后重抓"}
TRUTH={"held":"持有","miss":"抓空","descent":"随手下降","slip":"手物分离"}
NAVY="#102a40"
WHITE="#ffffff"
INK="#142f43"
TEXT="#405d71"
MUTE="#c5dce7"
PALE="#eaf1f4"
RULE="#d1dfe6"
VOTE="#465ba6"
SOFT="#edf0ff"
GREEN="#006c58"
RED="#ac381f"
BLUE="#1474a4"
ORANGE="#c46314"


def check(ok,msg):
    if not ok:raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def vote(record,method):
    """Use one training replicate only. Never average votes over seeds."""
    items=[v for v in record["votes"][method] if v["sd"]==SD]
    check(len(items)==1,"找不到指定训练种子或投票有重复")
    v=items[0]
    for k in ACTIONS:
        s=v["pred"][k]
        check(s["steps"]==steps(k,record["A"]) and 0<=s["p"]<=1
              and s["mm"]>=0 and abs(utility(s["p"],s["steps"],s["mm"])-s["utility"])<1.e-7,
              "预测成本与动作时长不一致")
    expected="accept" if record["first"]["pred"]=="held" else choose(v["pred"])
    check(v["action"]==expected,"动作与恢复前保存的预测不符")
    return v


def panel(plan):
    split=plan["split"]
    test=set(split["test"])
    check(len(test)==len(split["test"]) and not test.intersection(split["train"]+split["val"]),
          "布局分区重叠")
    rows=[]
    for j in plan["jobs"]:
        if j["stage"]!="test":continue
        name=j["name"]
        check(j["split"]=="test" and j["sd"]==SD and j["edge"] and j["A"] in (7,10)
              and name.startswith("v53d_") and name.replace("_","").isalnum(),
              "仅支持边缘修正组的正式测试记录")
        p=Path("runs")/name
        cfg=read(p/"config.json")
        check(all(cfg[k]==j[k] for k in ("stage","name","sd","edge","A","seeds","colors",
                                          "cases","bias","grip","deltas","order")),"配置或干预不匹配")
        decisions=read(p/"decisions.json")
        observed=read(p/"results.json")
        check(len(observed)==len(decisions)==len(j["seeds"])==10,"测试批次不完整")
        for i,(s,d,r) in enumerate(zip(j["seeds"],decisions,observed)):
            check(d["seed"]==r["seed"]==s and s in test and d["i"]==r["i"]==i and
                  d["color"]==r["color"]==j["colors"][i] and d["case"]==r["case"]==j["cases"][i]
                  and d["A"]==r["A"]==j["A"] and r["split"]=="test", "批次目标或时钟不一致")
            check(not d["branches"] and not ({"ok","truth"}&set(d["first"])) and
                  all(r["first"][k]==v for k,v in d["first"].items()) and
                  set(r["branches"])==set(ACTIONS), "决策前数据与执行记录不匹配")
            votes={g:vote(d,g) for g in ("INTACT","Obs")}
            check(all(v==vote(r,g) for g,v in votes.items()),"结果中保存的选择发生变化")
            first={k:r["first"][k] for k in ("start","end","ok","truth","pred","prob")}
            check(first["start"]==4 and first["end"]==30+j["A"],"首抓时钟有误")
            rows.append(dict(seed=s,A=j["A"],run=name,i=i,color=r["color"],kind=r["case"],
                             bias=j["bias"][i],grip=j["grip"][i],delta=j["deltas"][i],
                             first=first,branches=r["branches"],votes=votes))
    check(len(rows)==2*len(test)>0 and {(r["seed"],r["A"]) for r in rows}==
          {(s,a) for s in test for a in (7,10)}, "需等两档接近速度的完整正式测试结束")
    return rows


def select(rows):
    """Select for physical events only. No conditioning on a model's vote."""
    def ok(r,k):return bool(r["branches"][k]["ok"])
    def failed(r):return not r["first"]["ok"]
    def regrasp(r):return ok(r,"relocate") or ok(r,"search")
    def mixed(r):return len({ok(r,k) for k in ACTIONS})>1
    def split(r):return ok(r,"relocate")!=ok(r,"search")
    priority=[
        [("受控下降后复抬成功", lambda r:r["kind"]=="low" and r["first"]["truth"]=="descent"
                                      and failed(r) and ok(r,"lift")),
         ("受控下降后复抬成功", lambda r:r["kind"]=="low" and failed(r) and ok(r,"lift")),
         ("受控下降", lambda r:r["kind"]=="low")],
        [("重抓后通过", lambda r:r["kind"]!="low" and failed(r) and regrasp(r) and not ok(r,"lift")),
         ("重抓后通过", lambda r:failed(r) and regrasp(r))],
        [("两种重抓结果不同",lambda r:failed(r) and split(r)),
         ("两种重抓结果不同",split),
         ("三种恢复结果有差异",lambda r:failed(r) and mixed(r)),
         ("三种恢复结果有差异",mixed),
         ("三条分支均未通过",lambda r:failed(r) and not regrasp(r) and not ok(r,"lift")),
         ("保持成功的对照",lambda r:r["first"]["ok"])],
    ]
    picked=[]
    used=set()
    for group in priority:
        for title,rule in group:
            sample=next((r for r in rows if r["seed"] not in used and rule(r)),None)
            if sample is not None:
                used.add(sample["seed"])
                picked.append(dict(sample,title=title))
                break
    check(2<=len(picked)<=3,"没有足够的不同案例")
    return picked


def files(r,k):
    """File convention and packet boundary clock from trial56.py."""
    root=Path("runs")/r["run"]
    prefix="" if k=="first" else k+"_"
    q=r["first"]["end"]+(0 if k=="first" else steps(k,r["A"])//5)
    imgs=[root/f"{k}_{r['i']}_{q:03}_{camera}.jpg" for camera in (0,2)]
    return root/(prefix+"measured.npy"),root/(prefix+"centers.npy"),imgs


def evidence(r):
    """Recompute physical endpoints from each independent replay, omitting repeats."""
    root=Path("runs")/r["run"]
    slot,col=r["i"],r["color"]
    paths={p.name:sha(p) for p in [root/"config.json",root/"decisions.json",root/"results.json"]}
    results={}
    for key in ALL:
        fm,fc,images=files(r,key)
        m=np.load(fm,allow_pickle=False)[:,slot].astype(float)
        c=np.load(fc,allow_pickle=False)[:,slot].astype(float)
        for f in [fm,fc,*images]:paths[f.name]=sha(f)
        info=r["first"] if key=="first" else r["branches"][key]
        if key=="first":
            check(len(m)==len(c)==5*info["end"],"首抓长度有误")
            first_m,first_c=m,c
            rest=c[19,col,2]
            begin=4
            display_m,display_c=m[19:],c[19:]
            restore=None
        else:
            check(len(m)==len(c)==steps(key,r["A"])==info["steps"],"恢复长度有误")
            audit=root/(key+"_audit.json")
            paths[audit.name]=sha(audit)
            restore=max(map(float,read(audit).values()))
            check(0<=restore<=1.e-4,"该分支未能恢复到指定起点")
            display_m=np.concatenate([first_m[-1:],m])
            display_c=np.concatenate([first_c[-1:],c])
            distance=np.linalg.norm(np.diff(_tcp(display_m[:,7:]),axis=0),axis=1).sum()*1000
            check(abs(distance-info["mm"])<.1,"恢复路径与实测记录不符")
            m=np.concatenate([first_m[:20],m])
            c=np.concatenate([first_c[:20],c])
            begin=4 if key=="lift" else 18
        stats=measure(m,c,col,begin,len(m)//5)
        check(stats["strict"]==info["ok"] and stats["proxy"]==info["truth"],
              "物理计分复核失败")
        h=_tcp(display_m[:,7:])
        obj=display_c[:,col,:]
        check(np.isfinite(h).all() and np.isfinite(obj).all(),"观测含非有限值")
        results[key]=dict(ok=info["ok"],truth=info["truth"],steps=info["end"]*5 if key=="first" else info["steps"],
                          path_mm=info.get("mm"),restore_max=restore,tail=stats["tail_held_steps"],
                          gap=stats["last_dist_mm"],tip=h[-1].tolist(),obj=obj[-1].tolist(),
                          hand_mm=((h[:,2]-rest)*1000).tolist(),object_mm=((obj[:,2]-rest)*1000).tolist(),
                          images=[str(k.as_posix()) for k in images])
    return dict(r,checksums=paths,measured=results)


def condition(r):
    k=r["kind"]
    if k=="clean":return "未施加额外干预"
    if k=="low":return "受控干预    搬运末段降低手位"
    if k=="weak":return f"受控弱夹持    开度下限 {r['grip']:.3f}"
    if k=="late":return f"受控晚移    积木横移 {1000*np.linalg.norm(r['delta']):.0f} 毫米"
    x,y,z=r["bias"]
    return f"受控偏置    水平 {np.hypot(x,y):.0f} 毫米    向上 {z:g} 毫米"


def layout(r):
    return f"布局 {r['seed']}    /    "+("红块" if r["color"]==0 else "绿块")+f"    /    接近 {5*r['A']} 步"


def selected(r,method="INTACT"):
    action=r["votes"][method]["action"]
    return "first" if action=="accept" else action


@lru_cache(None)
def font(n):
    for p in ("/usr/share/fonts/wqy-microhei/wqy-microhei.ttc","/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
              "C:/Windows/Fonts/msyh.ttc"):
        if Path(p).is_file():return ImageFont.truetype(p,n)
    raise FileNotFoundError("需要中文字体")


def text(d,x,y,s,n=25,col=INK,anchor="lm",limit=None):
    while limit and n>16 and d.textlength(s,font=font(n))>limit:n-=1
    d.text((int(x),int(y)),s,fill=col,font=font(n),anchor=anchor)


def rect(d,x,y,w,h,c):
    d.rectangle((x,y,x+w-1,y+h-1),fill=c)


def status(d,x,y,ok):
    rect(d,x,y,159,42,"#dbf4ec" if ok else "#fbe5db")
    text(d,x+79,y+20,"实测通过" if ok else "实测未通过",24,GREEN if ok else RED,"mm")


def camera(im,record,x,y,w,h,view=0,zoom=False):
    with Image.open(record["images"][(0,2).index(view)]) as source:
        photo=source.convert("RGB")
    if zoom:
        # Both projected points derive from archived measurements. They only
        # determine the crop for inspection and never enter any decision.
        pts=[]
        for p in (record["tip"],record["obj"]):
            a,b,c=np.array(p)-[-.23765,-.25918,.287]
            f=686.209386/max(.1,.57357379*a-.8191539*c)
            pts.append([(640-f*b)*photo.width/1280,(360-f*(.8191539*a+.57357379*c))*photo.height/720])
        midpoint=np.mean(pts,axis=0)
        u,v=np.ptp(pts,axis=0)
        scale=photo.width/1280
        cw=min(photo.width, int(photo.height*w/h),round(max(300*scale,u+136*scale,(v+128*scale)*w/h)))
        ch=round(cw*h/w)
        left=int(np.clip(round(midpoint[0]-cw/2),0,photo.width-cw))
        top=int(np.clip(round(midpoint[1]-ch/2),0,photo.height-ch))
        photo=photo.crop((left,top,left+cw,top+ch))
    im.paste(ImageOps.pad(photo,(w,h),method=Image.Resampling.LANCZOS,color=NAVY),(x,y))


def chart(d,r,k,x,y,w,h,large=False):
    m=r["measured"][k]
    entries=r["measured"].values()
    high=max(max(max(b["hand_mm"]),max(b["object_mm"])) for b in entries)
    low=min(min(min(b["hand_mm"]),min(b["object_mm"])) for b in entries)
    ceiling=int(np.ceil((high+10)/40)*40)
    floor=min(-20,int(np.floor((low-4)/20)*20))
    def Y(z):return round(y+(ceiling-z)*h/(ceiling-floor))
    def X(i):return round(x+i*w/(len(m["hand_mm"])-1))
    rect(d,x,y,w,h,"#f1f6f9")
    d.line((x,Y(0),x+w,Y(0)),fill="#a9bcc9",width=1)
    for off in range(0,w-5,12):
        d.line((x+off,Y(20),x+off+5,Y(20)),fill="#a9bcc9",width=1)
    for values,col in ((m["hand_mm"],BLUE),(m["object_mm"],ORANGE)):
        points=[(X(i),Y(z)) for i,z in enumerate(values)]
        d.line(points,fill=col,width=4 if large else 3,joint="curve")
        a,b=points[-1]
        d.ellipse((a-4,b-4,a+4,b+4),fill=col)
    if large:
        for v in (ceiling,0):text(d,x-8,Y(v),str(v),18,TEXT,"rm")
        text(d,x,y+h+19,"落稳" if k=="first" else "分支起点",19,TEXT)
        text(d,x+w,y+h+19,"第 "+str(m["steps"])+" 步" if k=="first" else f"+ {m['steps']} 步",19,TEXT,"rm")


def legend(d,x,y):
    for label,color,offset in (("夹持点高度",BLUE,0),("积木高度",ORANGE,219)):
        rect(d,x+offset,y-3,39,6,color)
        text(d,x+offset+54,y,label,24,color)


def label(d,r,x,y,n=22):
    verdict=r["first"]["pred"]
    truth=r["first"]["truth"]
    text(d,x,y,"验证器判断    "+TRUTH[verdict],n,TEXT)
    text(d,x,y+37,"事后判定      "+TRUTH[truth],n,INK if truth==verdict else RED)

def overview(cases):
    height=359+len(cases)*408
    im=Image.new("RGB",(2400,height),PALE)
    d=ImageDraw.Draw(im)
    rect(d,0,0,2400,140,NAVY)
    text(d,40,49,"同一次抓取结束后，三种恢复动作各有什么结果？",45,WHITE)
    text(d,2358,49,"官方仿真    /    测试布局未参与训练    /    仅展示训练种子 601",26,MUTE,"rm")
    text(d,41,105,"三条分支分别从同一首抓快照恢复并实际执行。每列显示该动作结束时的前视局部图和高度曲线。",25,MUTE)
    text(d,2358,105,"按现象选例，不能代表总体成功率",24,MUTE,"rm")
    text(d,46,184,"条件与模型选择",28,INK)
    for k,name in enumerate(ALL):
        text(d,502+k*468+225,184,NAMES[name],29,INK,"mm")
    for i,r in enumerate(cases):
        y=219+408*i
        rect(d,38,y,448,388,WHITE)
        rect(d,38,y,6,388,VOTE)
        text(d,62,y+39,f"{i+1:02}    {r['title']}",29,INK,limit=395)
        text(d,62,y+91,layout(r),23,TEXT,limit=397)
        text(d,62,y+133,condition(r),23,ORANGE,limit=397)
        d.line((62,y+167,462,y+167),fill=RULE,width=2)
        label(d,r,62,y+201,23)
        for j,method in enumerate(("INTACT","Obs")):
            who="INTACT" if j==0 else "去特征"
            color=VOTE if j==0 else TEXT
            text(d,62,y+294+j*47,who,24,color)
            text(d,462,y+294+j*47,NAMES[r["votes"][method]["action"]],24,color,"rm")
        for k,name in enumerate(ALL):
            m=r["measured"][name]
            chosen=selected(r)==name
            x=502+468*k
            rect(d,x,y,452,388,SOFT if chosen else WHITE)
            if chosen:d.rectangle((x,y,x+451,y+387),outline=VOTE,width=4)
            if name=="first":
                desc=f"第 {m['steps']} 步"
            else:
                pred=r["votes"]["INTACT"]["pred"][name]
                desc=f"预测 {pred['p']:.1%}    +{m['steps']} 步"
            text(d,x+16,y+34,desc,22,VOTE if chosen else TEXT,limit=256)
            status(d,x+276,y+13,m["ok"])
            camera(im,m,x+14,y+66,424,186,zoom=True)
            chart(d,r,name,x+14,y+264,424,69)
            text(d,x+16,y+358,f"抬高 {m['object_mm'][-1]:.0f} 毫米",21,INK)
            text(d,x+436,y+358,f"距手 {m['gap']:.0f} 毫米",21,INK,"rm")
    base=height-113
    legend(d,40,base)
    d.rectangle((504,base-14,536,base+14),fill=SOFT,outline=VOTE,width=3)
    text(d,550,base,"INTACT 实际选择",24,VOTE)
    text(d,830,base,"预测为 INTACT 恢复头预估的成功概率。去特征组移除 Actor 隐藏特征。两组均根据验证器决定是否恢复。",23,TEXT,limit=1512)
    text(d,40,base+49,"所有结果按末 25 步计分，要求目标抬高至少 20 毫米、距夹持点不超过 40 毫米且无稳定错抓。曲线各自覆盖对应动作，虚线标出 20 毫米。每条分支的步数从快照起算。",23,TEXT,limit=2310)
    return im


def detail(r,idx):
    im=Image.new("RGB",(2400,1536),PALE)
    d=ImageDraw.Draw(im)
    rect(d,0,0,2400,164,NAVY)
    text(d,44,52,f"案例 {idx:02}    /    {r['title']}",41,WHITE)
    text(d,2355,52,"官方仿真    /    测试布局未参与训练    /    仅展示训练种子 601",26,MUTE,"rm")
    text(d,44,115,layout(r)+"    /    "+condition(r),27,MUTE)
    text(d,2355,115,f"首抓验证器判断为{TRUTH[r['first']['pred']]}，末步物理标签为{TRUTH[r['first']['truth']]}",26,WHITE,"rm")
    legend(d,44,211)
    text(d,484,211,"单位为毫米。前视局部图与右腕图来自同一计分时刻。",24,TEXT)
    text(d,2355,211,"INTACT 选 "+NAMES[r["votes"]["INTACT"]["action"]]+"    /    去特征组选 "+NAMES[r["votes"]["Obs"]["action"]],25,VOTE,"rm")
    for i,k in enumerate(ALL):
        x=40+i*584
        m=r["measured"][k]
        picked=k==selected(r)
        rect(d,x,257,568,1128,WHITE)
        if picked:d.rectangle((x,257,x+567,1384),outline=VOTE,width=5)
        text(d,x+22,304,NAMES[k],32,INK)
        status(d,x+389,283,m["ok"])
        camera(im,m,x+20,345,528,304,zoom=True)
        camera(im,m,x+20,663,264,198,view=2)
        text(d,x+308,690,"实测终点",23,TEXT)
        for j,(lab,num) in enumerate([("抬高",f"{m['object_mm'][-1]:.1f} mm"),
                                     ("距手",f"{m['gap']:.1f} mm"),("达标",f"{m['tail']}/25 步")]):
            text(d,x+308,737+j*48,lab,22,TEXT)
            text(d,x+546,737+j*48,num,23,INK,"rm")
        chart(d,r,k,x+66,893,474,141,True)
        d.line((x+24,1094,x+545,1094),fill=RULE,width=2)
        if k=="first":
            text(d,x+24,1137,"执行前的模型选择",24,INK)
            for num,method in enumerate(("INTACT","Obs")):
                vote=r["votes"][method]
                text(d,x+24,1195+num*54,"INTACT" if num==0 else "去特征组",24,VOTE if num==0 else TEXT)
                text(d,x+538,1195+num*54,NAMES[vote["action"]],24,INK,"rm")
            text(d,x+24,1332,"首抓通过时也实测三条恢复路径",21,TEXT,limit=515)
        else:
            for j,lab in enumerate(("成败","行程","效用")):
                text(d,x+280+115*j,1132,lab,21,TEXT,"mm")
            for j,method in enumerate(("INTACT","Obs","实测")):
                y=1194+58*j
                predicted=method!="实测"
                info=r["votes"][method]["pred"][k] if predicted else None
                vals=([f"{info['p']:.1%}",f"{info['mm']:.0f}",f"{info['utility']:.3f}"] if predicted else
                      ["通过" if m["ok"] else "未过",f"{m['path_mm']:.0f}",f"{utility(m['ok'],m['steps'],m['path_mm']):.3f}"])
                lab=["INTACT 预测","去特征组预测","仿真实测"][j]
                color=VOTE if j==0 else TEXT if j==1 else INK
                text(d,x+24,y,lab,22,color)
                for a,v in enumerate(vals):text(d,x+280+a*115,y,v,23,color,"mm")
    text(d,42,1438,"三种恢复从同一首抓快照独立执行。蓝框表示 INTACT 的选择。验证器判断仍持有时直接结束，否则选择预测效用最高的恢复动作。",24,TEXT)
    text(d,42,1490,"效用为成功概率或实测成败值，减去每步 0.0002 和夹持点每毫米行程 0.00002 的代价。通过要求末 25 步抬高至少 20 毫米、距手不超过 40 毫米且无稳定错抓。",23,TEXT,limit=2316)
    return im


def main():
    rows=panel(read(PLAN))
    cases=[evidence(r) for r in select(rows)]
    OUT.mkdir(parents=True,exist_ok=True)
    files={}
    def save(name,im):
        dest=OUT/name
        im.save(dest)
        files[name]=sha(dest)
    save("cases.png",overview(cases))
    for i,c in enumerate(cases,1):
        save(f"case_{i}.png",detail(c,i))
        print(i,c["seed"],c["title"],c["kind"],c["votes"]["INTACT"]["action"],
              "results",[(k,c["measured"][k]["ok"]) for k in ALL],flush=True)
    index=dict(plan_sha256=sha(PLAN),seed=SD,split="test",stage="test",panel=len(rows),images=files,
               source="单个训练种子 601。决策取决策快照 decisions.json，三种恢复取仿真实测，不用预测填补。重复执行的分支不加入选例。",
               selection="依计划顺序，布局去重。优先受控下降后复抬挽回、首抓失败且复抬无效时的重抓挽回、两种重抓结果不同。缺少时按实际分支结果降级列示。选例未使用预测优劣。",
               clock="首抓曲线从第20步落稳开始，恢复从首抓末步起。夹持点、积木相对高度均以第20步积木中心为零。照片取对应计分终点，前视裁剪按末步投影定位，未调整动作或计分。",
               caveat="快照复位不包含物理引擎的接触求解历史。案例不代表总体成功率，也不证明动作是最优解。",
               cases=cases)
    (OUT/"cases.json").write_text(json.dumps(index,ensure_ascii=False,indent=1,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":main()
