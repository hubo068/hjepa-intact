"""Generate numerical evidence only after all four VII runs have verified receipts."""
import os
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from science_delivery import digest,load,raster,save
from publish88 import table
from publish109 import outcomes,paired
from publish114 import controls,close,gaps
from panel66 import Figure,INK,LIGHT,ACCENT
from review118 import ALL,FIT,DEV,ROOTS,PAIR,RUNS,result
from stats118 import MAIN,DEVGROUPS,SEEDS,DEVTESTS,TESTS,near_tests,REFERENCE
from history116 import grasp,prior

DOC=Path("reports/v0.5.6")
TITLE="V056_feedback"
CHART=TITLE+"_paired.svg"


def training():
    models,dev=result(FIT,"fit"),result(FIT)
    rows=[]
    for g in MAIN:
        v=[dev[f"{g}_{s}"] for s in SEEDS]
        fits=[models[f"{g}_{s}"] for s in SEEDS]
        detail=["—"]*4 if g in MAIN[:4] else [fits[0]["learned"],fits[0]["logs"][-1]["step"],
                f'{mean(r["seconds"] for r in fits):.2f}',f'{max(r["peak_mb"] for r in fits):.1f}']
        rows.append([g,f"{100*REFERENCE[g]:g}%",*detail,
                    *[f"{mean(r[k] for r in v):.3f}" for k in ("mm","last","jaw","close_z_mm","hold_mm")]])
    return table(["组","参考","训练参数","更新","均秒","峰值 MB","五步","第五步","闭合度","闭爪 Z","持续夹持"],rows)


def motion(data,groups):
    rows=[]
    for g in groups:
        trials=[r for b in data["records"] for r in b["rows"] if r["group"]==g]
        t=[r["timing"] for r in trials]
        def count(k):return sum(v[k] for v in t)
        colors=[p for r in trials for p in r["pieces"].values()]
        valid=[r["track_mm"] for r in t if r["active"]]
        rows.append([g,f"{mean(valid):.2f}" if valid else "—",count("active"),count("phase_hit"),
                     count("skill_hit"),count("pairs"),count("stay"),count("back"),count("skip"),
                     sum(p["event"] for p in colors),sum(p["event"] and p["passed"] for p in colors),
                     sum(p["slip"] for p in colors)])
    return table(["组","跨包跟踪 mm","有效臂包","进度相同","技能相同","相邻对","停留","回退","跳进","搬运","搬运且放稳","滑落"],rows)


def resources():
    out=[]
    for run in ALL:
        d=RUNS/"research"/run
        c=load(d/"plan.json")["plan"]
        jobs=c["budget"]
        ev=load(d/"events.json")
        i=3 if run==FIT else 4
        cards=3 if run==FIT else len(c["campaign"]["device_schedule"]["visible"])
        seconds=(datetime.fromisoformat(ev[i]["at"])-datetime.fromisoformat(ev[i-1]["at"])).total_seconds()
        out.append([run,jobs.get("updates",0),jobs.get("episodes",0),jobs["gpu_seconds"],
                    f"{seconds*cards:.1f}","`"+digest(d/"plan.json")+"`"])
    return table(["运行","更新","局数","上限 GPU 秒","估计 GPU 秒","计划 SHA-256"],out)


def chart(d,s):
    size=s["pairs"]
    f=Figure(1150,893,"参考轨迹、阶段反馈与动力学的独立布局结果",
             f"每组 {size//2} 个根布局 × 2 个种子。右栏为实测双手间距小于 105 毫米的局数，不能直接判断碰撞。")
    f.data=[v.replace("V0.5.5","V0.5.6") for v in f.data]
    f.text(32,166,"模型 / 参考系数",18,INK,650)
    f.text(292,166,"三色整局成功",18,INK,650)
    f.text(715,166,"双手过近",18,INK,650)
    for i,g in enumerate(MAIN):
        y=186+i*40+sum(i>=k for k in (4,7,11))*10
        f.text(32,y+17,f"{g}   {100*REFERENCE[g]:g}%",17,INK,600)
        for k,x,color in (("event",292,ACCENT),("near",715,"#b9532d")):
            count=s["counts"][g][k]
            f.box(x,y,290,21,"#e9eef2",3)
            if count:f.box(x,y,290*count/size,21,color,3)
            f.text(x+303,y+17,f"{count}/{size}",17,INK,650)
    f.save(d/CHART)


def generate(d):
    dev,main=result(DEV),result(PAIR)
    t=dict(offline=training(),runs=resources(),prior=prior())
    chart(d,main["statistics"])
    for prefix,r,groups,tests in (("dev",dev,DEVGROUPS,DEVTESTS),("new",main,MAIN,TESTS)):
        s=r["statistics"]
        near=paired(dict(tests=s["near_tests"]),near_tests(groups))
        near=near.replace("新增/损失","减少/新增").replace("布局胜/负/平","布局改善/恶化/平")
        for k,v in dict(Result=outcomes(s,groups),Tests=paired(s,tests),Near=near,Motion=motion(r,groups),
                        Gap=gaps(r,groups),Red=close(s,groups),Ops=controls(s,groups)).items():
            t[prefix+k]=v
    b=main["records"]
    t["grasp"]=grasp([r for x in b for r in x["rows"]],[o for x in b for o in x["objects"]],
                     MAIN,main["statistics"]["pairs"])
    return t


def validate(d,items):
    md=DOC/(TITLE+".md")
    body=md.read_text(encoding="utf8")
    contents=generate(d)
    for part in contents.values():assert part in body,part[:100]
    assert body.count("\n| ")==sum(("\n"+v).count("\n| ") for v in contents.values())
    assert digest(d/CHART)==digest(DOC/CHART)
    raster(d/CHART,d/"paired.png")
    save(d/"images.json",dict(images=[dict(path="paired.png",width=1150,height=893)]))
    count=str(sum(result(k)["statistics"]["episodes"] for k in (DEV,PAIR)))
    save(d/"report.json",dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
         required=["Holm",count+" 局","200 局","下一步","盲测","固定","C101","6.25%","I11",CHART],
         forbidden=["TODO","@@"])))
    items.extend([("report","content",d/"report.json"),("figure","media",d/"images.json")])
    save(d/"published.json",{p.name:digest(p) for p in (md,DOC/CHART)})
