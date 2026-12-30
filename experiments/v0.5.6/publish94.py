"""Rebuild the reproduction tables from sealed numerical receipts only."""
from pathlib import Path
import os
import numpy as np
from review94 import BASE,RUNS,ALL,CORE,PUSH,FIT,ROOTS,PAIR,ONLINE,TESTS,SEEDS,result
from panel66 import Figure,ACCENT,INK,LIGHT
from publish88 import table
from science_delivery import digest,load,raster,save

DOC=Path.cwd()/"reports/v0.5.6"
TITLE="V056_original"
CHART=TITLE+"_pairs.svg"


def plots(stats,d):
    f=Figure(1060,548,"同一批布局上，整局成功率相差多少？",
        "每行均为前组减后组。点为配对差，横线为 95% 单项区间。向右代表前组成功率更高。")
    f.data=[s.replace("V0.5.5    /    SORT_BLOCKS","V0.5.6    /    INTACT    /    SORT_BLOCKS") for s in f.data]
    r=stats["tests"]
    bound=max(20,10*int(np.ceil(max(abs(v)*10 for k in TESTS for v in r[k]["ci"]))))
    def x(pp):
        return 537+290*pp/bound
    for a in [-bound,-bound/2,0,bound/2,bound]:
        f.box(x(a),175,2,293,"#8190a0" if not a else "#e4ebf1")
        f.text(x(a),160,f"{a:+g}" if a else "0",15,LIGHT,400,"middle")
    f.text(964,160,"差值（百分点）",15,LIGHT,400,"middle")
    for i,k in enumerate(TESTS):
        rec=r[k]
        y=197+i*49
        col=(ACCENT if i<3 else "#425e9b")
        f.text(30,y+6,k.replace("-"," − "),18,INK,600)
        lo,hi=[x(v*100) for v in rec["ci"]]
        f.box(lo,y-2,max(2,hi-lo),4,col,2)
        for pos in (lo,hi):
            f.box(pos,y-8,2,16,col)
        f.box(x(rec["delta"]*100)-7,y-7,14,14,col,7)
        f.text(964,y+6,f'{rec["delta"]*100:+.1f}',20,col,700,"middle")
    f.text(30,519,"20 个独立布局，每个布局两个训练种子。主判据为三色完整搬运、放稳、脱手及撤臂。显著性看正文 Holm 校正。",16,LIGHT)
    f.save(d/CHART)


def original():
    score=result(PUSH)["validation"]
    rows=[]
    for mode,label in (("normal","Direct"),("copy","复制当前状态"),("other_goal","跨轨换错目标图")):
        s=score["methods"][mode]
        rows.append([label]+[f"{v:.5f}" for v in s["block_mae"]+[s["mae"]]])
    return table(["给定条件","第 1 包","第 2 包","第 3 包","第 4 包","第 5 包","全部"],rows)


def offline():
    meta=load(RUNS/"research"/FIT/"plan.json")["plan"]["campaign"]
    rec=result(FIT,"fit")
    err=result(FIT)
    rows=[]
    for name in meta["groups"]:
        keys=[name+"_"+str(i) for i in SEEDS]
        x=rec[keys[0]]
        values=[np.mean([err[k][m] for k in keys]) for m in ("xyz_mm","last_mm","jaw")]
        rows.append([name,*[f"{v:.4f}" for v in values],f'{x["parameters"]/1e6:.2f}',
          f'{x["logs"][-1]["active"]/1e6:.2f}',f'{(x["actor_parameters"]+x["extra_parameters"])/1e6:.3f}',
          f'{np.mean([rec[k]["seconds"] for k in keys]):.1f}'])
    return table(["训练组","位置 mm","第 5 步 mm","开合误差","总参数 M","有梯度 M","动作头 M","秒/模型"],rows)


def intervention():
    diagnostic=result(PAIR,"fit")["development"]
    ref=diagnostic["reference"]
    rows=[["仅参考",f'{ref["xyz"]:.3f}',"—","—","—"]]
    for name in ("Hand","Abs","PredGoal","NoError","NoGoal"):
        rows.append([name]+[f'{np.mean([diagnostic[name+"_"+str(s)][k]["xyz"] for s in SEEDS]):.3f}'
                              for k in ("control","swapped","zero","change")])
    return table(["策略","正常误差","换目标误差","意图置零误差","换目标引起的动作变化"],rows)


def localization():
    items=load(BASE/(PAIR+".red95.json"))["rows"]
    rows=[]
    for g in ONLINE:
        grp=[r for r in items if r["group"]==g]
        assert len(grp)==40 and all("initial" in v and v["target"] for v in grp)
        def med(func):
            return f"{np.median([func(r) for r in grp]):.2f}"
        rows.append([g]+[med(lambda r:r["ticks"][t]["miss"]) for t in ("35","65","85")]+
             [med(lambda r:r[k]) for k in ("crossing","miss","vertical","offset","guard","track")])
    return table(["策略","步 35","步 65","步 85","首次闭爪步","闭爪距离","高度差","预测偏离","安全改动","跟踪误差"],rows)


def budget():
    rows=[]
    total=0.
    for branch in ALL:
        path=RUNS/"research"/branch
        p=load(path/"plan.json")["plan"]
        s=load(path/"state.json")
        seconds=0.
        for t in p["tasks"]:
            if t["cost"].get("gpu_seconds"):
                elapsed=load(path/s["accepted"][t["id"]]["path"]/"out/result.json")["elapsed_s"]
                seconds+=elapsed*{PUSH:1,FIT:4,ROOTS:2,PAIR:4}[branch]
        total+=seconds
        rows.append([branch,s["plan_sha256"][:12],p["budget"].get("gpu_seconds",0),f"{seconds:.1f}"])
    assert total<=57600
    rows.append(["合计","5 个批次",52200,f"{total:.1f}"])
    return table(["运行标识","冻结指纹前 12 位","预留卡秒","估算卡秒"],rows)


def generate(d):
    data=result(PAIR)
    s=data["statistics"]
    plots(s,d)
    raw,paired,ops,colors=[],[],[],[]
    for g in ONLINE:
        n=s["counts"][g]
        x=s["ops"][g]
        a=x["latency_ms"]
        raw.append([g,*[n[k] for k in ("native","passed","bridge","event")],f'{n["event"]/40:.1%}',
            *[s["by_training"][str(t)]["counts"][g]["event"] for t in SEEDS]])
        ops.append([g,x["selected"][1],x["axes_min"],f'{x["edit_rate"]:.2%}',
            f'{x["edit_fifth"]/x["fifth_total"]:.2%}',f'{x["wrist_gap"]:.2f}',f'{x["min_mm"]:.1f}',
            *[f"{a[k]:.1f}" for k in ("p50","p95","p99")],a["over_packet_period"]])
        def piece(k):
            return " / ".join(str(x["colors"][c][k]) for c in ("red","yellow","green"))
        colors.append([g,*[piece(k) for k in ("event","passed","empty","slip")],x["home"]])
    for k in TESTS:
        t=s["tests"][k]
        lo,hi=t["ci"]
        v=t["votes"]
        paired.append([k,f'{v["wins"]} / {v["losses"]}',f'{t["wins"]} / {t["losses"]} / {t["ties"]}',
                  f'{t["delta"]*100:+.1f}',f'{lo*100:+.1f} 至 {hi*100:+.1f}',f'{t["p"]:.6f}',f'{t["holm"]:.6f}'])
    second=data["second"]
    assert len(second)==40
    return [original(),offline(),
        table(["策略","原生命中","终态","交接","完整事件","完整率","3072","3073"],raw),
        table(["前组减后组","新增 / 损失","布局胜 / 负 / 平","差值","单项 95% 区间","原始 p","Holm p"],paired),
        table(["策略","搬运事件","放稳脱手","抓空迹象","滑落迹象","双腕归位"],colors),
        table(["策略","第 2 包","轴数","投影率","第 5 步","腕差 mm","最近 mm","P50","P95","P99","超时"],ops),
        table(["初始输入相同","首包实发相同","第二包计划变","参考变","投影前变","实发变","第 5 步变"],
          [[sum(v[k] for v in second) for k in ("same_inputs","first_equal","second_plan","second_base",
                                                   "second_raw","second_sent","second_fifth")]]),
        budget(),intervention(),localization()]


def validate(d,items):
    md=DOC/(TITLE+".md")
    text=md.read_text(encoding="utf8")
    for part in generate(d):
        assert part in text,part[:150]
    assert len({load(RUNS/"research"/name/"plan.json")["files"]["artifacts/v01/split.json"]
                for name in ALL})==1
    for name in ALL:
        frozen=load(RUNS/"research"/name/"plan.json")["files"]
        for k,h in frozen.items():
            if k.startswith("src/"):
                p=Path(__file__).with_name(Path(k).name)
                if p.is_file():
                    assert digest(p)==h,k
            if k.startswith("runs/research/") and k.split("/")[2] in ALL:
                assert digest(BASE/k)==h
    assert digest(d/CHART)==digest(DOC/CHART)
    raster(d/CHART,d/"paired.png")
    save(d/"images.json",dict(images=[dict(path="paired.png",width=1060,height=548)]))
    save(d/"report.json",dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
         required=["Holm","480 局","20 个","下一步","未启用 45 条最终盲测","Direct2","Copy2","NoError",
                   "2607.26056v2","69f8a2e96c00417a1df1b321e736d2e2634ebe30",CHART],forbidden=["TODO","@@"])))
    items.extend([("report","content",d/"report.json"),("figure","media",d/"images.json")])
    save(d/"published.json",{p.name:digest(p) for p in (md,DOC/CHART)})


if __name__=="__main__":
    folder=BASE/"tables94"
    folder.mkdir(exist_ok=True)
    for i,part in enumerate(generate(folder)):
        (folder/f"table{i}.md").write_text(part,encoding="utf8")
