"""Read-only publication tables from approved records. Each generated block is checked on release."""
import os
from pathlib import Path

import numpy as np

from science_delivery import save, digest, load, raster
from review99 import BASE, RUNS, ALL, REPLAY, FIT, DEV, ROOTS, PAIR, PRIOR, OLD, result
from stats96 import CUBE, MAIN, TESTS
from panel66 import Figure, INK, LIGHT, ACCENT
from publish88 import table

DOC=Path.cwd()/"reports/v0.5.6"
TITLE="V056_grasp"
CHART=TITLE+"_pairs.svg"
SEEDS=(3072,3073)


def fmt(x,places=2):
    return "—" if x is None else f"{x:.{places}f}"


def group(rows,g):
    return [r for r in rows if r["group"]==g]


def replay():
    models=result(REPLAY)["models"]
    rows=[]
    for g in ("Hand","Mean","NoFeedback","PredGoal","Split","I00","BC"):
        def pick(t,k):
            a=np.array([models[f"{g}_{s}"]["steps"][str(t)][k] for s in SEEDS])
            assert a.shape==(2,10)
            return fmt(np.median(a),3 if t==85 else 2)
        rows.append([g,pick(35,"xy"),pick(50,"xy"),pick(65,"xy"),pick(75,"dz"),
                     pick(85,"command"),pick(85,"teacher")])
    return table(["旧权重","35 水平","50 水平","65 水平","75 高差","85 闭合指令","85 示范"],rows)


def training():
    fit=result(FIT,"fit")
    val=result(FIT)
    out=[]
    for g in CUBE+MAIN[:4]:
        a=[val[f"{g}_{s}"] for s in SEEDS]
        b=[fit[f"{g}_{s}"] for s in SEEDS]
        out.append([g," / ".join(fmt(r["xyz_mm"]) for r in a),
               fmt(np.mean([r["last_mm"] for r in a])),
               *[fmt(np.median([r[k] for r in a]),3 if k=="grip85" else 2) for k in ("xy35","dz75","grip85")],
               fmt(np.mean([r["jaw"] for r in a]),4),
               fmt(sum(r["seconds"] for r in b),1)])
    return table(["新权重","双臂 XYZ 3072 / 3073","第 5 步","35 水平","75 高差","85 闭合","开合 MAE","两次训练秒"],out)


def rows_of(verified):
    return [r for b in verified["records"] for r in b["rows"]]


def motion(verified,groups):
    stats=verified["statistics"]
    rows=rows_of(verified)
    out=[]
    for g in groups:
        s=stats["red"][g]
        w=[r["red"]["vertical"] for r in group(rows,g) if r["red"]["vertical"] is not None]
        med=fmt(np.median(np.abs(w))) if w else "—"
        out.append([g,*(fmt(s["ticks"][str(t)]["miss"]) for t in (35,50,65)),
                    fmt(s["ticks"]["75"]["dz"]),s["closed"],fmt(s["crossing"],1),
                    fmt(s["miss"]),fmt(s["vertical"]),med,s["pickup"],stats["counts"][g]["event"]])
    return table(["组","35 水平","50 水平","65 水平","75 高差","已闭","闭合步","闭合水平","闭合高差","绝对高差","抓起","整局"],out)


def factors(dev):
    out=[]
    for k,label in (("loss","均值回归 − NLL"),("feedback","上包实发 − 实测基点"),("goal","预测目标 − 教师目标")):
        r=[label]
        for m in ("miss65","pickup","event"):
            x=dev["factors"][k][m]
            q=1 if m=="miss65" else 100
            lo,hi=x["ci"]
            r.append(f'{q*x["delta"]:+.2f} [{q*lo:+.2f}, {q*hi:+.2f}]')
        out.append(r)
    return table(["改动方向","65 水平差 mm","抓起差 pp","整局差 pp"],out)


def outcomes(s):
    rows=[]
    for g in MAIN:
        ops=s["ops"][g]
        r=ops["colors"]
        row=s["counts"][g]
        events=[s["by_training"][str(t)]["counts"][g]["event"] for t in SEEDS]
        rows.append([g,*[str(r[color]["pickup"])+"/"+str(r[color]["event"]) for color in ("red","yellow","green")],
                     ops["home"],*[row[k] for k in ("native","passed","bridge","event")],
                     " / ".join(str(v) for v in events)])
    return table(["组","红抓/搬","黄抓/搬","绿抓/搬","回家","原谓词","终态","交接窗","事件","3072 / 3073"],rows)


def paired(s):
    out=[]
    for name in TESTS:
        v=s["tests"][name]
        lo,hi=v["ci"]
        out.append([name,f'{v["votes"]["wins"]} / {v["votes"]["losses"]}',
                    f'{v["wins"]} / {v["losses"]} / {v["ties"]}',f'{100*v["delta"]:+.1f}',
                    f'[{100*lo:+.1f}, {100*hi:+.1f}]',f'{v["p"]:.5f}',f'{v["holm"]:.5f}'])
    return table(["前减后","新增 / 损失","布局胜 / 负 / 平","差 pp","单项 95% 区间","双侧 p","Holm p"],out)


def operations(s):
    out=[]
    for g in MAIN:
        r=s["ops"][g]
        a=r["latency_ms"]
        assert r["total"]==319200 and r["task_edits"]==0 and a["n"]==456
        out.append([g,r["axes_min"],r["edits"],fmt(100*r["edit_rate"],3)+"%",r["edit_fifth"],
                    fmt(r["wrist_gap"]),fmt(r["min_mm"]),*[fmt(a[k],1) for k in ("p50","p95","p99")],
                    a["over_packet_period"]])
    return table(["组","轴数","投影数","比例","第 5 步","腕差 mm","最近 mm","P50","P95","P99","超时"],out)

def chart(d,s):
    f=Figure(1080,600,"红块能否抓起，整局能否完成",
             "每格是同一布局下两个训练种子的成功次数。左右两图布局顺序一致，每行共 40 局。")
    f.data=[v.replace("V0.5.5    /    SORT_BLOCKS","V0.5.6    /    SORT_BLOCKS") for v in f.data]
    for j,(title,k) in enumerate((("红块连续抓起","pickup"),("完整三色事件","event"))):
        x=150+j*458
        f.text(x,171,title,21,INK,700)
        for i,g in enumerate(MAIN):
            y=194+i*44
            if j==0:
                f.text(32,y+22,g,19,INK,700)
            for a,seed in enumerate(s["seeds"]):
                v=s["map"][k][str(seed)][g]
                f.box(x+a*19,y,17,30,["#ebf0f4","#83c2b8","#05645c"][v],3)
                f.text(x+a*19+8.5,y+21,str(v),14,"#ffffff" if v==2 else INK,700,"middle")
            f.text(x+395,y+22,str(s["counts"][g][k])+"/40",16,INK,700)
        for ii in (0,4,9,14,19):
            f.text(x+ii*19+8.5,525,str(ii+1),14,LIGHT,400,"middle")
    f.text(32,569,"横轴按布局编号从小到大排列。每局若有一块未完成，或双腕未按要求回家，都不计入右图成功。",17,LIGHT)
    f.save(d/CHART)


def decisions(d,dev,main):
    from cross99 import check
    save(d/"independent.json",check(dev,main))
    s=main["statistics"]
    rr=rows_of(main)
    heat={m:{str(l):{g:sum(int(r["event"] if m=="event" else r["red"]["pickup"])
          for r in group(rr,g) if r["seed"]==l) for g in MAIN} for l in s["seeds"]} for m in ("pickup","event")}
    assert heat["event"]==s["by_layout"]
    chart(d,dict(s,map=heat))
    x=s["red"]["Full"]
    y=s["red"]["Split"]
    rows=[]
    for label,goal,v,ok in [
            ("红块抓起率","≥ 70%",100*x["pickup"]/x["n"],lambda v:v>=70),
            ("闭合水平距离中位数","≤ 15 mm",x["miss"],lambda v:v<=15),
            ("闭合高差中位数的绝对值","≤ 10 mm",abs(x["vertical"]) if x["vertical"] is not None else None,lambda v:v<=10),
            ("与 Split 的闭合步中位数之差的绝对值","≤ 5 步",
             abs(x["crossing"]-y["crossing"]) if None not in (x["crossing"],y["crossing"]) else None,lambda v:v<=5)]:
        rows.append([label,goal,fmt(v),"达到" if v is not None and ok(v) else "未达到"])
    return table(["Full 工程目标","冻结要求","实测","判定"],rows)


def detail(s):
    out=[]
    for g in MAIN:
        r=s["red"][g]
        a=s["ops"][g]["colors"]["red"]
        out.append([g,r["target"],r["targeted_closed"],
                    *(fmt(r[k]) for k in ("initial","stale","offset","guard","track")),
                    a["empty"],a["slip"],a["separated"]])
    return table(["组","已定位","定位且闭合","初始定位","目标偏移","合成偏差","投影","跟踪","抓空","滑落","分离"],out)


def archive():
    rows=[]
    for name in ALL:
        p=RUNS/"research"/name/"plan.json"
        b=load(p)["plan"]["budget"]
        rows.append([name,b.get("updates",0),b.get("episodes",0),b.get("gpu_seconds",0),"`"+digest(p)+"`"])
    return table(["运行","更新","计分局","GPU 秒上限","冻结计划 SHA-256"],rows)



def transfer(name,groups):
    from explain99 import compare
    source=BASE/(name+".explain.json")
    rows=compare(name,RUNS/"research"/name,load(source),Path("experiments"))
    out=[]
    for g in groups:
        rr=group(rows,g)
        def med(t,k):
            return fmt(np.median([r["ticks"][str(t)][k] for r in rr]),3 if "grip" in k else 2)
        out.append([g,*[med(65,k) for k in ("ref","actor","safety","tracking","miss")],
                    *[med(85,k) for k in ("raw_grip","sent_grip","grip")]])
    return table(["组","参考水平","合成水平","投影改动","手部跟踪","实测水平","合成闭合","实发闭合","实测闭合"],out)



def per_color(main):
    from carry99 import check,COLORS
    obs=check(RUNS/"research"/PAIR,load(BASE/(PAIR+".carry.json")))
    out=[]
    for g in ("Full","Split"):
        for seed in SEEDS:
            for color in COLORS:
                rows=[r for r in obs if (r["training"],r["group"],r["color"])==(seed,g,color)]
                assert len(rows)==20
                detected=[r for r in rows if "miss" in r]
                def med(k):
                    return fmt(np.median([r[k] for r in detected]),1) if detected else "—"
                def count(k):
                    return sum(r[k] for r in rows)
                out.append([g,seed,color,count("target"),len(detected),
                            *(med(k) for k in ("delay","stale","offset","miss","vertical")),
                            count("empty"),count("event"),count("passed")])
    return table(["策略","种子","块","定位","定位且闭合","闭合步","目标偏离","合成偏离","水平","高差","抓空","搬运","放稳"],out)


def example(main):
    root=main["statistics"]["seeds"][0]
    out=[]
    for g in MAIN:
        for s in SEEDS:
            r,=[r for r in rows_of(main) if r["group"]==g and r["seed"]==root and r["training"]==s]
            red=r["red"]
            code="".join(str(int(r["pieces"][c]["passed"])) for c in ("red","yellow","green"))
            out.append([root,g,s,fmt(red["ticks"]["65"]["miss"]),fmt(red["crossing"],0),
                       fmt(red["miss"]),fmt(red["vertical"]),int(red["pickup"]),code,int(r["event"])])
    return table(["布局","组","种子","65 水平","闭合步","闭合水平","闭合高差","红抓起","红黄绿放稳","整局"],out)


def overview(s):
    x=s["red"]["Full"]
    score=lambda g:s["counts"][g]["event"]
    assert x["n"]==40
    t=s["red"]["Split"]["crossing"]
    hit=(x["pickup"]>=28 and x["closed"]>0 and x["miss"]<=15 and abs(x["vertical"])<=10
         and t is not None and abs(x["crossing"]-t)<=5)
    supported=any(v["delta"]>0 and v["holm"]<.05 for v in s["tests"].values())
    engineering="红块抓取达标" if hit else "红块抓取未全部达标"
    finding="部分整局比较有显著优势" if supported else "整局优势尚未证实"
    same="与 Split 一致" if t==x["crossing"] else f'Split 为第 {fmt(t,1)} 步'
    return (f'**{engineering}，{finding}。** 在 20 个新布局、两个训练种子的配对评测中，'
            f'Full 抓起红块 {x["pickup"]}/40。闭合时水平距离中位数 {fmt(x["miss"])} 毫米，高差中位数 {fmt(x["vertical"])} 毫米，'
            f'闭合中位时刻为第 {fmt(x["crossing"],0)} 步，{same}。整局成功 Full {score("Full")}/40、'
            f'Split {score("Split")}/40、I00 {score("I00")}/40、BC {score("BC")}/40。')


def generate(d):
    dv=result(DEV)
    main=result(PAIR)
    s=main["statistics"]
    return [replay(),training(),motion(dv,CUBE+MAIN[:4]),factors(dv["statistics"]),
            motion(main,MAIN),decisions(d,dv,main),detail(s),outcomes(s),paired(s),operations(s),archive(),transfer(DEV,CUBE+MAIN[:4]),transfer(PAIR,MAIN),
            per_color(main),example(main),overview(s)]


def validate(d,items):
    md=DOC/(TITLE+".md")
    text=md.read_text(encoding="utf8")
    tables=generate(d)
    for part in tables:
        assert text.count(part)==1,part[:100]
    assert sum(t.startswith("|") for t in text.splitlines())==sum(len(t.splitlines()) for t in tables if t.startswith("|"))
    assert len({load(RUNS/"research"/run/"plan.json")["files"]["artifacts/v01/split.json"] for run in ALL})==1
    for run in ALL:
        for k,h in load(RUNS/"research"/run/"plan.json")["files"].items():
            if k.startswith("src/"):
                p=Path(__file__).with_name(Path(k).name)
                if p.is_file():
                    assert digest(p)==h,k
            if k.startswith("runs/research/") and k.split("/")[2] in ALL:
                assert digest(BASE/k)==h
    assert digest(d/CHART)==digest(DOC/CHART)
    raster(d/CHART,d/"pairs.png")
    save(d/"images.json",dict(images=[dict(path="pairs.png",width=1080,height=600)]))
    save(d/"report.json",dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
         required=["Holm","400 局","120 局","280 局","20 个","下一步","未启用 45 条最终盲测",
                   "DropF","DropI","C101","NoneAux","固定",CHART],forbidden=["TODO","@@"])))
    items.extend([("report","content",d/"report.json"),("figure","media",d/"images.json")])
    save(d/"published.json",{p.name:digest(p) for p in (md,DOC/CHART)})


if __name__=="__main__":
    folder=BASE/"tables99"
    folder.mkdir(exist_ok=True)
    for i,part in enumerate(generate(folder)):
        (folder/f"table{i}.md").write_text(part,encoding="utf8")
