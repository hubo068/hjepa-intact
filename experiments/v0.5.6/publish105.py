"""Generate the goal audit report evidence without PyTorch or private weights."""
from pathlib import Path
from statistics import mean
import os
import numpy as np
from publish88 import table
from panel66 import Figure,INK,LIGHT,ACCENT
from review105 import ALL,BASE,RUNS,result,digest,load,save
from science_delivery import raster

DOC=Path("reports/v0.5.6")
TITLE="V056_goal"
CHART=TITLE+"_audit.svg"
MODELS=("C100","C101","Stable")
METHODS=("Pred","Copy","Roll","Bank","Teacher","Masked","Ref")


def fmt(v):
    return f"{v:.3f}" if abs(v)>=.0005 or v==0 else f"{v:.2e}"


def scopes(a):
    yield from ((m,[a[f"{m}_{i}"] for i in (3072,3073)]) for m in MODELS)


def scores(a):
    rows=[]
    for key,x in sorted(a.items()):
        rows.append([key,fmt(x["full_mm"]),*[fmt(x["cells"][m]["all"]["mean"][0]) for m in METHODS]])
    return table(["固定权重","1140 包","预测","零意图","置换","检索","教师","遮误差教师","仅参考"],rows)


def latent(a):
    rows=[]
    for model,sets in scopes(a):
        for method in ("Pred","Bank","Teacher","Masked","Copy","Roll"):
            r=[v["cells"][method] for v in sets]
            errors=np.array([np.array(c["all"]["by_root"])[:,1] for c in r])
            control=np.array([np.array(v["cells"]["Pred"]["all"]["by_root"])[:,1] for v in sets])
            rows.append([model,method,fmt(mean(v["state_rmse"] for v in r)),
                         fmt(mean(v["all"]["mean"][0] for v in r)),
                         fmt(mean(v["all"]["mean"][3] for v in r)),
                         " / ".join(str(t) for t in (errors>control).sum(1))])
    return table(["模型","目标","隐状态 RMSE","动作误差","与预测动作差","预测更准的根数"],rows)


def subgroups(a):
    rows=[]
    for name,sets in scopes(a):
        def avg(method,key,idx=0):
            return mean(v["cells"][method][key]["mean"][idx] for v in sets)
        for key in ("same_taught","same_other","cross","idle"):
            rows.append([name,key,sets[0]["cells"]["Pred"][key]["n"],
                         *[fmt(avg(method,key)) for method in ("Pred","Copy","Roll","Teacher")],
                         fmt(avg("Roll",key,3)),fmt(avg("Pred",key,1)),fmt(avg("Pred",key,2))])
    return table(["模型","分层","单种子臂包","预测","零意图","置换","教师","置换动作变化","预测第五步","夹爪误差"],rows)


def response(a):
    rows=[]
    for name,v in sorted(a.items()):
        groups=v["contrast"]["groups"]
        for cond in ("green","shift","color","wait"):
            c=groups[cond]
            def delta(code):
                s=c["cells"][code]
                rel="" if s["fifth_along_mm"] is None else f' / {s["fifth_along_mm"]:+.3f}'
                return fmt(s["fifth_mm"])+rel
            rows.append([name,cond,c["n"],fmt(c["latent_rms"]),*[delta(k) for k in ("NR","RN","NN")]])
    return table(["模型","任务改变","布局","目标变化","只换网络条件","只换参考","同时换"],rows)


def spatial(a):
    rows=[]
    for name,sets in scopes(a):
        for i,s in enumerate(("抓取","搬运","放置","撤回"),1):
            for channel in ("block","paper"):
                group=[r for x in sets for r in x["rows"] if r["skill"]==i and r["channel"]==channel]
                value=lambda k:fmt(mean(r[k] for r in group))
                rows.append([name,s,channel,len(group)//2,*[value(k) for k in
                    ("latent_rms","net_xyz_mm","net_mm","ref_mm","total_mm")],
                    f'{100*mean(r["net_mm"]>0 for r in group):.1f}%'])
    return table(["模型","技能","改动","单种子轴数","目标变化","网络模长","网络沿轴","参考沿轴","合成沿轴","网络同向"],rows)


def chart(d,a):
    f=Figure(1080,465,"固定同一动作头，换掉目标会怎样",
             "两种子平均，每个种子 10 条开发轨迹、1,110 包。数值为相对记录指令的双臂位置平均误差，越低越好。")
    f.data=[s.replace("V0.5.5","V0.5.6") for s in f.data]
    for i,(k,t,color) in enumerate([("Pred","预测目标",ACCENT),("Teacher","三包后教师","#64809b"),
                                    ("Copy","零意图","#ba7732"),("Roll","跨轨置换","#a84b45")]):
        x=35+i*206
        f.box(x,143,16,16,color,3)
        f.text(x+25,157,t,16,INK)
        for j,(model,sets) in enumerate(scopes(a)):
            x=63+333*j+64*i
            mm=mean(v["cells"][k]["all"]["mean"][0] for v in sets)
            f.box(x,377-mm*23,42,mm*23,color,3)
            f.text(x+21,368-mm*23,f"{mm:.2f}",15,INK,600,"middle")
            if i==0:f.text(x+117,407,model,19,INK,700,"middle")
    f.text(34,447,"单位为毫米。教师看到了真实未来，仅供离线分析。三组均有参考轨迹与固定派工。",16,LIGHT)
    f.save(d/CHART)


def generate(d):
    a,b=map(result,ALL)
    chart(d,a)
    return dict(scores=scores(a),latent=latent(a),subgroups=subgroups(a),response=response(a),spatial=spatial(b))


def validate(d,items):
    md=DOC/(TITLE+".md")
    text=md.read_text(encoding="utf8")
    parts=generate(d)
    for value in parts.values():assert text.count(value)==1
    assert text.count("\n| ")==sum(("\n"+v).count("\n| ") for v in parts.values())
    assert digest(d/CHART)==digest(DOC/CHART)
    for run in ALL:assert digest(RUNS/"research"/run/"plan.json") in text
    assert str(result(ALL[1],"pilot")["params"]) in text
    raster(d/CHART,d/"goals.png")
    save(d/"images.json",dict(images=[dict(path="goals.png",width=1080,height=465)]))
    save(d/"report.json",dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
         required=["1,110","1,140","C101","手位","未训练","零意图","下一步","盲测",CHART],forbidden=["TODO","@@"])))
    items.extend([("report","content",d/"report.json"),("figure","media",d/"images.json")])
    save(d/"published.json",{p.name:digest(p) for p in (md,DOC/CHART)})
