"""Release tables and chart, generated from frozen decisions and physical records."""
from pathlib import Path
import os
from itertools import product
import numpy as np
from science_delivery import save, digest, load, raster
from review104 import BASE, RUNS, ALL, FORK, FIT, DEV, ROOTS, PAIR, result
from panel66 import Figure, INK, LIGHT, ACCENT
from publish88 import table
from publish99 import fmt, rows_of, group
from stats104 import MAIN, DEVGROUPS, SEEDS, TESTS
from forkreport100 import summarize

DOC=Path.cwd()/"reports/v0.5.6"
TITLE="V056_switch"
CHART=TITLE+"_paired.svg"


def fork():
    info=summarize(result(FORK),result("v056_dev98"))
    return ["\n\n".join((cap,body)) for cap,body in zip(info["captions"],info["tables"])]


def shadow():
    a=result("v056_repair103")
    assert len(a["rows"])==480 and len(a["batches"])==4
    return ["\n\n".join((cap,body)) for cap,body in zip(a["captions"],a["tables"])]


def inverse():
    x=result(FIT,"pilot")["inverse"]
    r=[[g,*[f'{x[g][k]:.6g}' for k in ("measured_l1","tracking_l1","prev_l1","views_l1","perturb_loss")]]
       for g in ("C101","Vis","Stable")]
    return table(["网络","后继实测梯度","后继误差梯度","后继历史梯度","后继视觉梯度","扰动损失改变量"],r)


def vision():
    report=result(DEV,"pilot")["stress"]
    rows=[]
    for tag in ("train00","dev"):
        for color in ("yellow","green"):
            for case in ("clean","masked"):
                x=report["full"][tag]["summary"][color][case]
                rows.append([tag,color,case,x["n"],x["direct"],x["used"],x["good"],x["over15"],x["missing"]])
    return table(["来源","块","观测","样本","原检测","补定位","距真值 ≤15 mm","超出","仍缺失"],rows)


def development():
    z=result(DEV)
    rows=[]
    for g in ("C101","Full",*DEVGROUPS):
        x=result("v056_dev98") if g in ("C101","Full") else z
        a=x["statistics"]["ops"][g]["colors"]
        mm=result("v056_fit97" if g=="Full" else FIT)[g+"_3072"]["xyz_mm"]
        rows.append([g,fmt(mm),a["red"]["pickup"],a["red"]["slip"],a["yellow"]["pickup"],
                     a["green"]["pickup"],a["green"]["passed"],x["statistics"]["counts"][g]["event"]])
    return table(["组","离线 mm","红抓起","红滑落","黄抓起","绿抓起","绿放稳","完整事件"],rows)


def factors():
    cube=result(DEV)["cube"]
    out=[]
    for k in ("swing","axis","shape"):
        def effect(m):
            a=cube["factors"][k][m]
            lo,hi=a["ci"]
            return f'{100*a["delta"]:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]'
        out.append([k,*(effect(m) for m in ("red_slip","green_pickup","event"))])
    return table(["启用项","红滑落差","绿抓起差","完整事件差"],out)


def outcomes(s):
    rows=[]
    for g in MAIN:
        a=s["counts"][g]
        r=s["ops"][g]["colors"]
        events=[s["by_training"][str(t)]["counts"][g]["event"] for t in SEEDS]
        rows.append([g,*["/".join(str(r[c][k]) for k in ("pickup","event","passed")) for c in ("red","yellow","green")],
             s["ops"][g]["home"],*[a[k] for k in ("native","passed","bridge","event")],
             " / ".join(str(v) for v in events)])
    return table(["组","红抓/搬/放","黄抓/搬/放","绿抓/搬/放","撤回","原谓词","终态","交接窗","整局","3072 / 3073 / 3074"],rows)


def engineering(main):
    s=main["statistics"]
    rr=rows_of(main)
    rows=[]
    for g in MAIN:
        r=group(rr,g)
        x=s["counts"][g]
        assert len(r)==90
        active=[v for v in r if v["visual"][1]["used"]]
        direct=sum(v["visual"][1]["direct"] for v in r)
        assert direct+len(active)==x["yellow_target"]
        eligible=[v for v in main["records"] if v["rows"][0]["group"]==g]
        risk=[row for b in eligible for row in b["objects"] if row["color"]=="yellow"]
        targets={(r["seed"],r["training"]) for r in active}
        obs=[r["initial"] for r in risk if (r["seed"],r["training"]) in targets and "initial" in r]
        near=sum(v<=15 for v in obs)
        greens=[r for b in eligible for r in b["objects"] if r["color"]=="green" and "miss" in r]
        gap=fmt(np.median([x["miss"] for x in greens])) if greens else "—"
        rows.append([g,x["pickup"],x["red_slip"],direct,len(active),len(obs),near,
            sum(v["pieces"]["yellow"]["pickup"] for v in active),x["yellow_target"],x["green_pickup"],len(greens),gap])
    return table(["组","红抓起","红滑落","黄原定位","黄补","补后有测量","其中 ≤15 mm","补后抓起","黄总定位","绿抓起","绿已定位闭合","绿水平 mm"],rows)


def breakdown(main):
    rows=[]
    for g in ("Stable","StableNone","C101","BC"):
        cases=[(x,y["pieces"]["green"]) for b in main["records"] if b["rows"][0]["group"]==g
               for x,y in zip([v for v in b["objects"] if v["color"]=="green"],b["rows"])]
        assert len(cases)==90 and all((r["seed"],r["training"])==(u["seed"],u["training"])
            for b in main["records"] if b["rows"][0]["group"]==g
            for r,u in zip([v for v in b["objects"] if v["color"]=="green"],b["rows"]))
        for ok in (True,False):
            part=[v for v,p in cases if bool(p["pickup"])==ok]
            z=[v for v in part if "miss" in v]
            rows.append([g,"抓起" if ok else "未抓起",len(part),len(z),
                *[fmt(np.median([v[k] for v in z])) if z else "—" for k in
                  ("initial","stale","offset","guard","track","miss","vertical")]])
    return table(["模型","绿块","局数","有测量","派工误差","闭合时目标误差","合成偏离目标","投影","跟踪","最终水平","垂直差"],rows)


def slips(main):
    rows=[]
    for r in group(rows_of(main),"Stable"):
        red=r["pieces"]["red"]
        if red["slip"]:
            rows.append([r["seed"],r["training"],fmt(r["red"]["miss"]),
                         red["first_proof"],red["first_slip"],int(red["passed"])])
    assert len(rows)==main["statistics"]["counts"]["Stable"]["red_slip"]
    return table(["布局","种子","闭合水平 mm","持有证据步","滑落确认步","红放稳"],sorted(rows))


def primary(s):
    rows=[]
    for name in TESTS:
        a=s["tests"][name]
        lo,hi=a["ci"]
        rows.append([name,f'{a["votes"]["wins"]}/{a["votes"]["losses"]}',
            f'{a["wins"]}/{a["losses"]}/{a["ties"]}',f'{100*a["delta"]:+.2f}',
            f'[{100*lo:+.2f}, {100*hi:+.2f}]',f'{a["p"]:.6f}',f'{a["holm"]:.6f}'])
    return table(["比较","增/减","布局胜/负/平","差 pp","单项 95% 区间","原始 p","Holm p"],rows)


def ops(s):
    out=[]
    fit=result(FIT,"fit")
    val=result(FIT)
    for g in MAIN:
        r=s["ops"][g]
        a=r["latency_ms"]
        assert r["total"]==718200 and r["task_edits"]==0 and a["n"]==1026
        pool=[fit[f"{g}_{t}"] for t in SEEDS]
        mm=np.mean([val[f"{g}_{t}"]["xyz_mm"] for t in SEEDS])
        out.append([g,fmt(mm),fmt(pool[0].get("params",pool[0].get("parameters"))/1e6),
            fmt(np.mean([v["seconds"] for v in pool]),1),r["axes_min"],fmt(100*r["edit_rate"],3)+"%",r["edit_fifth"],
            fmt(r["wrist_gap"]),fmt(r["min_mm"]),*[fmt(a[k],1) for k in ("p50","p95","p99")],a["over_packet_period"]])
    return table(["组","离线 mm","参数 M","训练秒","轴数","投影","第 5 步","腕差","最近","P50","P95","P99","超时"],out)


def plans():
    out=[]
    for run in ALL:
        p=RUNS/"research"/run/"plan.json"
        b=load(p)["plan"]["budget"]
        out.append([run,b.get("updates",0),b.get("episodes",0),b.get("gpu_seconds",0),"`"+digest(p)+"`"])
    return table(["运行","更新","局数","GPU 秒上限","冻结 SHA-256"],out)

def chart(d,s):
    f=Figure(1080,570,"同一起点下，整局成功率相差多少",
            "每项用 Stable 减对应组，圆点是配对差，横线为按 30 个布局聚类的单项 95% 区间。单位为百分点。")
    f.data=[v.replace("V0.5.5    /    SORT_BLOCKS","V0.5.6    /    SORT_BLOCKS") for v in f.data]
    width=max(abs(x) for t in TESTS for x in s["tests"][t]["ci"])
    limit=max(10,10*int(np.ceil(10*width)))
    def pos(x):return 525+300*x/limit
    for q in (-limit,-limit/2,0,limit/2,limit):
        f.box(pos(q)-1,153,2,327,"#90a1ad" if q==0 else "#e7edf0")
        f.text(pos(q),505,f'{q:.0f}',15,LIGHT,400,"middle")
    for i,k in enumerate(TESTS):
        y=174+47*i
        a=s["tests"][k]
        lo,hi=[100*x for x in a["ci"]]
        c=ACCENT if a["delta"]>=0 else "#aa4e2b"
        f.text(30,y+6,k.split("-")[1],18,INK,600)
        f.box(pos(lo),y-2,max(pos(hi)-pos(lo),1),4,c)
        for x in [lo,hi]:f.box(pos(x)-1,y-8,2,16,c)
        f.box(pos(100*a["delta"])-7,y-7,14,14,c,7)
        f.text(862,y+6,f'{100*a["delta"]:+.1f}  [{lo:+.1f}, {hi:+.1f}]',16,INK,600)
    f.text(30,546,"每组 90 局，含三个训练种子。向右表示 Stable 成功率更高。显著性以正文七项 Holm 校正结果为准。",17,LIGHT)
    f.save(d/CHART)


def generate(d):
    main=result(PAIR)
    s=main["statistics"]
    chart(d,s)
    return dict(fork="\n\n".join(fork()),shadow="\n\n".join(shadow()),inverse=inverse(),vision=vision(),
                development=development(),factors=factors(),outcomes=outcomes(s),engineering=engineering(main),
                breakdown=breakdown(main),slips=slips(main),tests=primary(s),ops=ops(s),plans=plans())


def validate(d,items):
    md=DOC/(TITLE+".md")
    text=md.read_text(encoding="utf8")
    contents=generate(d)
    for part in contents.values():
        assert text.count(part)==1,part[:100]
    assert text.count("\n| ")==sum(("\n"+v).count("\n| ") for v in contents.values())
    assert len({load(RUNS/"research"/k/"plan.json")["files"]["artifacts/v01/split.json"] for k in ALL})==1
    assert digest(d/CHART)==digest(DOC/CHART)
    raster(d/CHART,d/"paired.png")
    save(d/"images.json",dict(images=[dict(path="paired.png",width=1080,height=570)]))
    save(d/"report.json",dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
         required=["Holm","900 局","100 局","80 局","720 局","30 个","下一步","未启用 45 条最终盲测",
                   "StableNoF","StableNoI","C101","StableNone","固定",CHART],forbidden=["TODO","@@"])))
    items.extend([("report","content",d/"report.json"),("figure","media",d/"images.json")])
    save(d/"published.json",{p.name:digest(p) for p in (md,DOC/CHART)})


if __name__=="__main__":
    folder=BASE/"tables104"
    folder.mkdir(exist_ok=True)
    for k,part in generate(folder).items():
        (folder/(k+".md")).write_text(part,encoding="utf8")
