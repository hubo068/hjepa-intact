"""Recompute the numerical tables and SVG from the checked V0.5.6 VI records."""
from statistics import mean,median
from pathlib import Path
from datetime import datetime
import os
from science_delivery import save,load,digest,raster
from review114 import FIT,DEV,ROOTS,PAIR,SHADOW,ALL,RUNS,BASE,result
from stats114 import SEEDS,DEVGROUPS,MAIN,TESTS,DEVTESTS,NEARTESTS,REFERENCE
from publish109 import outcomes, paired, name
from publish88 import table
from panel66 import Figure,INK,LIGHT,ACCENT

TITLE="V056_relative"
CHART=TITLE+"_paired.svg"
DOC=Path("reports/v0.5.6")


def resources():
    out=[]
    for run in ALL:
        d=RUNS/"research"/run
        cfg=load(d/"plan.json")["plan"]["budget"]
        events=load(d/"events.json")
        i=3 if run==FIT else 4
        cards={FIT:3,DEV:3,ROOTS:2,PAIR:3,SHADOW:0}[run]
        delta=(datetime.fromisoformat(events[i]["at"])-datetime.fromisoformat(events[i-1]["at"])).total_seconds()
        out.append([run,cfg.get("updates",0),cfg.get("episodes",0),cfg.get("gpu_seconds",0),
                    f"{cards*delta:.1f}","`"+digest(d/"plan.json")+"`"])
    return table(["运行","更新","局数","预留 GPU 秒","估计 GPU 秒","冻结 SHA-256"],out)


def moments(pilot):
    rows=[]
    for alpha in (".25",".125",".0"):
        stat=pilot["stats"]["0"+alpha]
        for j,arm in [(0,"左"),(7,"右")]:
            def xyz(k):
                return " / ".join(f"{n*1000:.3f}" for n in stat[k][j:j+3])
            rows.append([f"{float(alpha):.1%}",arm,xyz("mean"),xyz("std"),
                         " / ".join(f"{v:.4f}" for v in stat["std"][j+3:j+6]),f'{stat["std"][j+6]:.5f}'])
    return table(["系数","臂","XYZ 均值 mm","XYZ 标准差 mm","旋转标准差 rad","开合标准差"],rows)


def offline(a):
    rows=[]
    for g in DEVGROUPS:
        pair=[a[f"{g}_{s}"] for s in SEEDS]
        def avg(field,k):
            return f"{mean(y[field][k] for y in pair):.3f}"
        def response(skill,channel,branch):
            records=[r for item in pair for r in item["sweep"] if r["channel"]==channel and r["skill"]==skill]
            value=sum(r["n"]*r[branch+"_mm"] for r in records)/sum(r["n"] for r in records)
            return f"{value:.4f}".replace("-0.0000","0.0000")
        rows.append([name(g),avg("off","mm"),avg("pred","mm"),avg("pred","last"),avg("pred","jaw"),
                     *[response(k,c,b) for k,c in ((1,"block"),(3,"paper")) for b in ("net","total")]])
    return table(["组","关闭新头","五步均值","第五步","开合","抓取网络","抓取合成","放置网络","放置合成"],rows)


def gradient(pilot,trained):
    rows=[]
    for g in DEVGROUPS[4:]:
        a,b=[trained[f"{g}_{s}"] for s in SEEDS]
        r=pilot["probes"][g]
        rows.append([g,a["learned"],f'{r["grad"]:.5f}',f'{r["safety"]:.5f}',
                     *[f'{x["logs"][-1]["fit"]:.5f}' for x in (a,b)],
                     f'{(a["seconds"]+b["seconds"])/2:.1f}',f'{max(a["peak_mb"],b["peak_mb"]):.1f}'])
    return table(["组","更新参数","总梯度","间距梯度","末批 3072","末批 3073","均秒","峰值 MB"],rows)


def controls(s,groups):
    rows=[]
    for g in groups:
        r=s["ops"][g]
        assert r["task_edits"]==0 and r["total"]==7980*s["pairs"]
        a=r["latency_ms"]
        rows.append([name(g),r["axes_min"],f'{100*r["edit_rate"]:.3f}%',r["edit_fifth"],
                    f'{r["wrist_gap"]:.2f}',*[f'{a[k]:.1f}' for k in ("p50","p95","p99")],
                    f'{a["over_packet_period"]}/{a["n"]}'])
    return table(["组","有效项","投影","第五步","腕差 mm","P50","P95","P99","超时"],rows)


def close(s,groups):
    out=[]
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"
    for g in groups:
        v=s["red"][g]
        assert v["n"]==s["pairs"] and v["pickup"]==s["ops"][g]["colors"]["red"]["pickup"]
        out.append([name(g),f'{v["closed"]}/{v["n"]}',v["targeted_closed"],
                    fmt(v["ticks"]["65"]["miss"]),*[fmt(v[k]) for k in
                    ("crossing","miss","vertical","offset","stale","guard","track")]])
    return table(["组","闭合/总数","闭合且定位","65 步","闭合步","平面偏差","高度差",
                  "合成偏差","目标偏差","保护改动","跟踪偏差"],out)


def later(data, groups):
    """Descriptive diagnostics only, conditional on detection and measured closure."""
    rows=[]
    for g in groups:
        trials=[r for b in data["records"] for r in b["rows"] if r["group"]==g]
        bank={(r["seed"],r["training"]): r for r in trials}
        assert len(trials)==len(bank)==data["statistics"]["pairs"]
        for c,label in ((1,"黄"),(2,"绿")):
            color=("red","yellow","green")[c]
            arm=[o for b in data["records"] for o in b["objects"]
                 if o["group"]==g and o["color"]==color]
            assert len(arm)==len(bank) and {(o["seed"],o["training"]) for o in arm}==set(bank)
            for o in arm:
                tr=bank[o["seed"],o["training"]]
                assert o["target"]==tr["targets"][c]
                assert o["crossing"] is None or 21+140*c<=o["crossing"]<=290+140*c
                assert all(o[k]==tr["pieces"][color][k] for k in ("empty","event","passed"))
            hit=[o for o in arm if o["target"] and o["crossing"] is not None]
            lost=sum(not o["target"] for o in arm)
            def mid(k):
                return f'{median(o[k] for o in hit):.2f}' if hit else "—"
            rows.append([name(g), label, lost, len(arm)-lost-len(hit), len(hit),
                         *[mid(k) for k in ("miss","stale","offset","guard","track")],
                         sum(o["empty"] for o in arm)])
    return table(["组","块","未定位","定位未闭合","定位且闭合","平面偏差","目标偏差",
                  "合成偏差","保护改动","跟踪偏差","抓空"],rows)


def examples(data):
    """Two illustrative paired cases, post hoc. No additional hypothesis tests."""
    bank={(r["seed"],r["training"],r["group"]):r for b in data["records"] for r in b["rows"]}
    obs={(o["seed"],o["training"],o["group"],o["color"]):o for b in data["records"] for o in b["objects"]}
    ids={(a,b) for a,b,g in bank}
    assert len(ids)==40 and len(bank)==320 and len(obs)==960
    joint=sum(bank[a,b,"T12"]["event"] and bank[a,b,"R12"]["event"] for a,b in ids)
    a,b=min(ids,key=lambda x:bank[x+("G6Half",)]["min_mm"])
    g=bank[a,b,"G6Half"]
    t=bank[a,b,"T12"]
    assert not g["event"] and t["event"]
    p=obs[121140186,3072,"R12","green"]
    q=obs[121140186,3072,"D12","green"]
    assert p["passed"] and q["empty"] and bank[121140186,3072,"R12"]["event"]
    assert not bank[121140186,3072,"D12"]["event"]
    return (f"**现场一，实发留出了距离，手却仍然靠得很近。** 取 G6 直接减半后实测距离最小的一局，"
            f"布局 {a}、种子 {b}。第 {g['min_step']} 步的实发间距为 {g['gaps']['sent']['at_actual_min']:.1f} 毫米，"
            f"实测只有 {g['min_mm']:.1f} 毫米。该局未完成。相同起点的 T12 全程最小间距为 "
            f"{t['min_mm']:.1f} 毫米，完成三色。这是两条连续执行轨迹，不能把结果归于单步替换。\n\n"
            f"**现场二，平面对准仍可能抓空。** 布局 121140186、种子 3072，两组均定位到绿块。"
            f"R12 第 {p['crossing']} 步闭合，水平偏差 {p['miss']:.2f} 毫米，高度差 {p['vertical']:.2f} 毫米，完成整局。"
            f"D12 第 {q['crossing']} 步闭合，水平偏差更小，为 {q['miss']:.2f} 毫米，"
            f"但手高出积木中心 {q['vertical']:.2f} 毫米，绿块抓空。前段动作也不同，不能只凭这一局认定间距损失导致抓空。\n\n"
            f"**同分不代表行为相同。** T12 与 R12 共同成功 {joint} 局，另有 "
            f"{sum(bank[a,b,'T12']['event']!=bank[a,b,'R12']['event'] for a,b in ids)} 局结果相反。"
            "两组直接比较不在预定七项中。")


def gaps(data,groups):
    out=[]
    for g in groups:
        rows=[r for b in data["records"] for r in b["rows"] if r["group"]==g]
        info=data["statistics"]["ops"][g]
        assert len(rows)==info["n"]
        worst=min(rows,key=lambda r:r["min_mm"])
        def freq(k):
            z=[r["gaps"][k]["near"] for r in rows]
            return f'{sum(v>0 for v in z)} / {sum(z)}'
        out.append([name(g),*[freq(k) for k in ("raw","sent","actual")],
                    f'{info["near_episodes"]}/{len(rows)}',f'{info["min_mm"]:.1f}',
                    f'{worst["seed"]} / {worst["training"]}',worst["min_step"]])
    return table(["组","合成 局/步","实发 局/步","实测 局/步","整局近距","最小 mm","布局 / 种子","步"],out)


def near(s):
    return paired(dict(tests=s["near_tests"]),NEARTESTS).replace("新增/损失","减少/新增").replace("布局胜/负/平","布局改善/恶化/平")


def shadows(shadow):
    out=[]
    rows=shadow["rows"]
    worst=min(rows,key=lambda r:r["min_mm"])
    for g in shadow["groups"]:
        def mid(mode,key,field="xy_mm"):
            return f'{median(r["models"][g][mode]["by_step"][key][field] for r in rows):.2f}'
        def count(mode):
            return sum(r["models"][g][mode]["n_near"] for r in rows)
        out.append([name(g),mid("raw","s65"),mid("raw","closing","at_xy_mm"),mid("sent","closing","at_xy_mm"),
                    count("raw"),count("sent"),
                    *[f'{worst["models"][g][mode]["by_step"]["closest"]["mm"]:.1f}' for mode in ("raw","sent")]])
    return table(["组","65 步合成","闭合合成","闭合实发候选","合成近距包","投影后近距包","现场合成间距","现场投影后"],out)

def chart(d,s):
    f=Figure(1180,708,"减少参考轨迹时，能否完成三色分拣并保持双手间距",
             "每组 20 个新根布局 × 2 个训练种子。两栏共用 0 至 40 局刻度。右栏按双手工具中心间距统计。")
    f.data=[v.replace("V0.5.5","V0.5.6") for v in f.data]
    f.text(31,162,"模型与参考系数",19,INK,650)
    f.text(320,162,"整局成功 · 越多越好",19,INK,650)
    f.text(757,162,"近距局 · 越少越好",19,INK,650)
    labels=("C101   25%","G6   25%","G6   12.5%","T12   12.5% · 重训",
            "N12   12.5% · 新尺度","R12   12.5% · 相对坐标","D12   12.5% · 间距损失","D0   0% · 间距损失")
    for i,(g,label) in enumerate(zip(MAIN,labels,strict=True)):
        y=188+i*50
        f.text(31,y+19,label,17,INK,600)
        for key,x,color in (("event",320,ACCENT),("near",757,"#b9532d")):
            n=s["counts"][g][key]
            assert s["pairs"]==40 and 0<=n<=40
            f.box(x,y,300,24,"#e9eef2",4)
            if n:f.box(x,y,300*n/40,24,color,4)
            f.text(x+316,y+19,str(n)+"/40",17,INK,650)
    for x in (320,757):
        for k in range(3):f.text(x+150*k,595,str(k*20),15,LIGHT,400,("start","middle","end")[k])
    f.text(31,644,"近距局为全程至少一次双手间距小于 105 毫米。该指标不能判定是否发生碰撞。",17,LIGHT)
    f.text(31,676,"三色搬运、稳定放置、脱手和撤回全部通过才计整局成功。两栏分别做根布局配对和 Holm 校正。",17,LIGHT)
    f.save(d/CHART)


def generate(d):
    dev,main=result(DEV),result(PAIR)
    tables=dict(scale=moments(result(FIT,"pilot")),train=gradient(result(FIT,"pilot"),result(FIT,"fit")),
                offline=offline(result(FIT)),shadow=shadows(result(SHADOW)),runs=resources(),later=later(main,MAIN),
                examples=examples(main))
    chart(d,main["statistics"])
    for prefix,r,groups,tests in (("dev",dev,DEVGROUPS,DEVTESTS),("new",main,MAIN,TESTS)):
        s=r["statistics"]
        for k,v in dict(Result=outcomes(s,groups),Tests=paired(s,tests),Near=near(s),
                        Gap=gaps(r,groups),Red=close(s,groups),Ops=controls(s,groups)).items():
            tables[prefix+k]=v
    return tables


def validate(d,items):
    md=DOC/(TITLE+".md")
    text=md.read_text(encoding="utf8")
    contents=generate(d)
    for part in contents.values():assert text.count(part)==1,part[:100]
    assert text.count("\n| ")==sum(("\n"+v).count("\n| ") for v in contents.values())
    assert digest(d/CHART)==digest(DOC/CHART)
    raster(d/CHART,d/"paired.png")
    save(d/"images.json",dict(images=[dict(path="paired.png",width=1180,height=708)]))
    save(d/"report.json",dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
         required=["Holm","560 局","240 局","320 局","20 个","下一步","盲测","固定","C101","12.5%",CHART],
         forbidden=["TODO","@@"])))
    items.extend([("report","content",d/"report.json"),("figure","media",d/"images.json")])
    save(d/"published.json",{p.name:digest(p) for p in (md,DOC/CHART)})
