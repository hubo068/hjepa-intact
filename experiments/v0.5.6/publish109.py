"""Produce only from the signed per-stage outputs. Rebuild on each release."""
import os
from pathlib import Path
from statistics import mean
from datetime import datetime
from science_delivery import save,digest,load,raster
from review109 import ALL,FIT,DEV,ROOTS,PAIR,DETAIL,RUNS,BASE,result
from stats109 import DEVGROUPS,DEVTESTS,MAIN,TESTS,SEEDS,REFERENCE
from publish88 import table
from panel66 import Figure,INK,LIGHT,ACCENT

TITLE="V056_adapter"
CHART=TITLE+"_results.svg"
DOC=Path("reports/v0.5.6")
LABELS=dict(G6Half="G6·12.5%",G6Zero="G6·0%",G6="G6·25%")


def name(g):
    return LABELS.get(g,g)


def offline(a):
    rows=[]
    for g in DEVGROUPS+MAIN[2:]:
        v=[a[f"{g}_{s}"] for s in SEEDS]
        def mm(k,t="mm"):
            return f'{mean(x[k][t] for x in v):.3f}'
        rows.append([name(g),f'{mean(x["rmse"] for x in v):.4f}',
                     *[f'{x["pred"]["mm"]:.3f}' for x in v],mm("pred"),mm("pred","last"),
                     mm("pred","jaw"),mm("copy"),mm("roll"),mm("ref")])
    return table(["组","隐目标 RMSE","3072","3073","平均","第 5 步","开合","零意图","置换","仅参考"],rows)


def goal_audit(a):
    rows=[]
    for g in DEVGROUPS[1:]:
        v=[a[f"{g}_{s}"] for s in SEEDS]
        def count(k):return " / ".join([str(x["valid"][k]) for x in v])
        rows.append([g,v[0]["learned"],*[count(k) for k in ("n5","n15","nend","nrel","nexec")],
                     f'{mean(x["seconds"] for x in v):.1f}',f'{max(x["peak_mb"] for x in v):.1f}'])
    return table(["组","更新参数","5 步","15 步","技能终点","物体关系","动作一致","训练秒","峰值 MB"],rows)


def sensitivity(a,b):
    rows=[]
    for g in DEVGROUPS:
        def weighted(skill,channel,k):
            pool=[x for s in SEEDS for x in a[f"{g}_{s}"]["sweep"]
                  if x["skill"]==skill and x["channel"]==channel]
            return sum(x[k]*x["n"] for x in pool)/sum(x["n"] for x in pool)
        v=[b[f"{g}_{s}"]["summary"]["action"]["all"] for s in SEEDS]
        rows.append([g,*[f'{weighted(i,c,k):.5f}' for i,c in ((1,"block"),(3,"paper"))
                         for k in ("net_mm","net_xyz_mm","ref_mm")],
                    *[f'{mean(x[k] for x in v):.5f}' for k in ("latent_rms","move_mm","delta_mm")]])
    return table(["组","抓取沿轴","抓取模长","参考沿轴","放置沿轴","放置模长","放置参考","换坐标隐目标差","换后末点差","误差增量"],rows)


def detail(b):
    rows=[]
    for g in DEVGROUPS:
        vals=[b[f"{g}_{s}"]["summary"]["action"] for s in SEEDS]
        assert all([v[k]["n"] for k in ("same","cross","idle","tail")]==[820,280,10,30] for v in vals)
        rows.append([g,*[f'{mean(v[k]["mm"] for v in vals):.3f}' for k in ("same","cross","idle","tail")]])
    return table(["组","连续技能 820","跨界 280","空闲 10","尾段 30"],rows)


def readout(b):
    rows=[]
    for g in ("G5","G6"):
        for label in ("all","taught","other"):
            v=[b[f"{g}_{s}"]["summary"]["relation"][label] for s in SEEDS]
            assert v[0]["n"]==v[1]["n"]
            total=lambda k:sum(y[k] for y in v)
            tp,fp,fn,tn=map(total,("tp","fp","fn","tn"))
            def rate(t,n):return f"{100*t/n:.1f}%" if n else "—"
            rows.append([g,label,v[0]["n"],*[f"{mean(x[k] for x in v):.2f}" for k in ("xyz_mm","relative_mm")],
                         tp,fp,fn,tn,rate(tp,tp+fp),rate(tp,tp+fn)])
    return table(["组","子集","单种子臂包","物体 mm","手物 mm","真阳","误报","漏报","真阴","精确率","召回率"],rows)


def outcomes(s,groups):
    out=[]
    for g in groups:
        n=s["counts"][g]
        color=s["ops"][g]["colors"]
        out.append([name(g),*["/".join(str(color[c][k]) for k in ("pickup","event","passed")) for c in ("red","yellow","green")],
                    s["ops"][g]["home"],n["native"],n["passed"],n["bridge"],n["event"],
                    " / ".join(str(s["by_training"][str(t)]["counts"][g]["event"]) for t in SEEDS)])
    return table(["组","红抓/搬/放","黄抓/搬/放","绿抓/搬/放","撤回","原谓词","终态","交接窗","整局","3072 / 3073"],out)


def paired(s,tests):
    rows=[]
    for test in tests:
        r=s["tests"][test]
        lo,hi=r["ci"]
        rows.append([" − ".join(name(k) for k in test.split("-")),
                     f'{r["votes"]["wins"]}/{r["votes"]["losses"]}',f'{r["wins"]}/{r["losses"]}/{r["ties"]}',
                     f'{100*r["delta"]:+.1f}',f'[{100*lo:+.1f}, {100*hi:+.1f}]',
                     f'{r["p"]:.6f}',f'{r["holm"]:.6f}'])
    return table(["比较","新增/损失","布局胜/负/平","差值 pp","单项 95% 区间","p","Holm p"],rows)


def closure(dev,main):
    out=[]
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"
    for tag,s,groups in (("开发",dev,DEVGROUPS),("新布局",main,MAIN)):
        for g in groups:
            v=s["red"][g]
            assert v["n"]==s["pairs"] and v["pickup"]==s["ops"][g]["colors"]["red"]["pickup"]
            out.append([tag,name(g),f'{v["closed"]}/{v["n"]}',v["targeted_closed"],
                        fmt(v["ticks"]["65"]["miss"]),*[fmt(v[k]) for k in
                        ("crossing","miss","vertical","offset","stale","guard","track")]])
    return table(["样本","组","闭合/总数","闭合且定位","65 步","闭合步","平面偏差","高度差",
                  "合成偏差","目标偏差","保护改动","跟踪偏差"],out)


def controls(dev,main):
    out=[]
    for tag,s,groups in (("开发",dev,DEVGROUPS),("新布局",main,MAIN)):
        for g in groups:
            r=s["ops"][g]
            timing=r["latency_ms"]
            assert r["total"]==7980*s["pairs"] and r["task_edits"]==0
            out.append([tag,name(g),r["axes_min"],f'{100*r["edit_rate"]:.3f}%',r["edit_fifth"],
                       f'{r["wrist_gap"]:.2f}',f'{r["min_mm"]:.1f}',r["near_episodes"],
                       *[f'{timing[k]:.1f}' for k in ("p50","p95","p99")],
                       f'{timing["over_packet_period"]}/{timing["n"]}'])
    return table(["样本","组","有效项","投影","第 5 步","腕差","最近","近距局","P50","P95","P99","超时"],out)


def resources():
    out=[]
    for run in ALL:
        d=RUNS/"research"/run
        cfg=load(d/"plan.json")["plan"]["budget"]
        events=load(d/"events.json")
        i=3 if run==FIT else 4
        cards={FIT:4, DEV:4, ROOTS:2, PAIR:3, DETAIL:0}[run]
        if run in (ROOTS,PAIR):
            assert len(load(d/"plan.json")["plan"]["campaign"]["device_schedule"]["visible"])==cards
        delta=(datetime.fromisoformat(events[i]["at"])-datetime.fromisoformat(events[i-1]["at"])).total_seconds()
        out.append([run,cfg.get("updates",0),cfg.get("episodes",0),cfg.get("gpu_seconds",0),
                    f"{cards*delta:.1f}","`"+digest(d/"plan.json")+"`"])
    return table(["运行","更新","局数","预留 GPU 秒","估计 GPU 秒","冻结 SHA-256"],out)


def chart(d,dev,main):
    f=Figure(1160,590,"换目标生成器、降低拟合参考后，能否完成三色分拣",
             "每组取两个训练种子的全部结果。柱长表示完整物理事件通过率，右侧标出成功局数和总局数。")
    f.data=[s.replace("V0.5.5","V0.5.6") for s in f.data]
    f.box(575,145,1,350,"#d0dae0")
    for x,s,groups,title in ((30,dev,DEVGROUPS,"开发  /  10 个布局，参考均为 25%"),(606,main,MAIN,"新布局  /  20 个布局，后三组共用 G6 权重")):
        f.text(x,173,title,21,INK,650)
        for i,g in enumerate(groups):
            y=207+i*55
            v=s["counts"][g]["event"]
            n=s["pairs"]
            f.text(x,y+19,name(g),17,INK,650)
            f.box(x+109,y,279,24,"#edf2f5",4)
            if v:f.box(x+109,y,279*v/n,24,"#687f97" if g=="C101" else ACCENT,4)
            f.text(x+401,y+19,f"{v}/{n}  {100*v/n:.1f}%",17,INK,600)
        f.text(x+109,499,"0%",14,LIGHT)
        f.text(x+388,499,"100%",14,LIGHT,400,"end")
    f.text(31,544,"G3 固定跨度，G4 加多跨度，G5 加物体关系，G6 加动作一致性。C101 为保留的旧模型。",17,LIGHT)
    f.text(31,571,"左右两栏使用不同布局。只在同一栏内比较，统计结论见按布局配对和 Holm 校正的结果。",17,LIGHT)
    f.save(d/CHART)


def generate(d):
    a=result(FIT)
    b=result(DETAIL)
    dev=result(DEV)["statistics"]
    main=result(PAIR)["statistics"]
    chart(d,dev,main)
    return dict(gradient=goal_audit(result(FIT,"fit")),offline=offline(a),sensitivity=sensitivity(a,b),
       detail=detail(b),readout=readout(b),development=outcomes(dev,DEVGROUPS),confirm=outcomes(main,MAIN),
       exploratory=paired(dev,DEVTESTS),tests=paired(main,TESTS),ops=controls(dev,main),closure=closure(dev,main),plans=resources())


def validate(d,items):
    md=DOC/(TITLE+".md")
    text=md.read_text(encoding="utf8")
    contents=generate(d)
    for part in contents.values():assert text.count(part)==1,part[:100]
    assert text.count("\n| ")==sum(("\n"+v).count("\n| ") for v in contents.values())
    assert digest(d/CHART)==digest(DOC/CHART)
    raster(d/CHART,d/"paired.png")
    save(d/"images.json",dict(images=[dict(path="paired.png",width=1160,height=590)]))
    save(d/"report.json",dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
         required=["Holm","260 局","100 局","160 局","20 个","下一步","盲测","固定","C101","12.5%",CHART],
         forbidden=["TODO","@@"])))
    items.extend([("report","content",d/"report.json"),("figure","media",d/"images.json")])
    save(d/"published.json",{p.name:digest(p) for p in (md,DOC/CHART)})
