"""Rebuild printed tables and image from authenticated receipts. No fitting here."""
import os
from pathlib import Path
from datetime import datetime
from statistics import mean, median
from collections import Counter
import numpy as np
from science_delivery import digest,load,raster,save
from publish88 import table
from review121 import (result,BASE,RUNS,SCENE,FIT,DEV,ROOTS,PAIR,HIGH,HDEV,HPAIR,MT,MDEV,MPAIR,ALL)
from stats124 import DG,PG,HG,LOWTEST,HIGHTEST,LOW,SEEDS
from panel66 import Figure,INK,ACCENT
DOCS=[Path("reports")/v/f"{s}.md" for v,s in (("v0.5.6","V056_spatial"),("v0.6","V06_control"),("v0.6","V06_joint"))]
FIG="V056_spatial_paired.svg"
def num(v):
    return f"{v:.3f}"
def low():
    dev=result(FIT)
    fits=result(FIT,"fit")
    probes=result(FIT,"pilot")["probes"]
    old=result("v056_fit116")
    rows=[]
    probe=[]
    for g in LOW:
        keys=[f"{g}_{s}" for s in SEEDS]
        rows.append([g,fits[keys[0]]["learned"],num(probes[g]["linear_flops_per_batch"]/1.e9),
          f'{mean(fits[k]["seconds"] for k in keys):.1f}',num(mean(old[k]["mm"] for k in keys)),
          *[num(mean(dev[k][item] for k in keys)) for item in ("mm","last","close_z_mm","hold_mm")]])
        probe.append([g,*[f'{mean(dev[k]["intervention"][a]["mm"] for k in keys):.4f}'
           for a in ("actor_off","zero_intent","permute_goal","shift_latent","shift_full")]])
    return dict(fit=table(["模型","训练参数","十亿次运算","秒","上轮","本轮","第五步","闭爪高度","保持闭合"],rows),
        bypass=table(["模型","关 Actor","零意图","跨轨换目标","仅隐目标横移","全部目标横移"],probe))

def yellow(rows,groups):
    out=[]
    for g in groups:
        a=[r for r in rows if r["group"]==g]
        c=Counter(r["status"] for r in a)
        lost=sum(c[k] for k in ("block","paper","both"))
        assert sum(c.values())==len(a)>0
        assert not set(c)-{"block","paper","both","empty","no_lift","incomplete_transfer","slip","not_placed","not_home","complete"}
        sel=[r for r in a if "miss" in r]
        assert len(sel)+lost<=len(a)
        out.append([g,len(a),"/".join(str(c[k]) for k in ("block","paper","both")),
                    *[c[k] for k in ("empty","no_lift","incomplete_transfer","slip","not_placed","not_home","complete")]])
    return table(["组","局","缺块/纸/均缺","抓空","未证抬升","搬运不足","滑落","未放稳","未撤回","黄完成且撤回"],out)

def diagnose(rows,groups):
    body=[]
    for g in groups:
        for name,select in (("空",lambda r:r["status"]=="empty"),("搬",lambda r:r["event"])):
            v=[r for r in rows if r["group"]==g and "miss" in r and select(r)]
            body.append([g,name,len(v),*[f"{median(r[k] for r in v):.2f}" if v else "—"
                         for k in ("closed","vertical","vz","stale","offset","guard","track","miss")]])
    return table(["组","类","有效","步","高度","竖速","目标","合成","保护","跟踪","手物"],body)

def outcomes(r,groups):
    s=r["statistics"]
    rows=[]
    for g in groups:
        a=[x for b in r["records"] for x in b["rows"] if x["group"]==g]
        assert len(a)==s["pairs"]
        row=s["counts"][g]
        cols=["/".join(str(sum(u["pieces"][c][k] for u in a)) for k in ("pickup","event","passed"))
              for c in ("red","yellow","green")]
        rows.append([g,*cols,sum(u["home"] for u in a),row["native"],row["passed"],row["event"],
                     "/".join(str(s["by_training"][str(t)]["counts"][g]["event"]) for t in s["training"])])
    return table(["组","红抓/搬/放","黄抓/搬/放","绿抓/搬/放","撤回","原谓词","终态","整局","各种子"],rows)
def ops(r,groups):
    s=r["statistics"]
    rows=[]
    for g in groups:
        a=s["ops"][g]
        t=a["latency_ms"]
        assert not a["task_edits"] and a["total"]==7980*s["pairs"]
        rows.append([g,a["axes_min"],f'{a["edit_rate"]*100:.3f}%',a["edit_fifth"],f'{a["wrist_gap"]:.2f}',
            a["near_episodes"],f'{a["min_mm"]:.1f}',*[f'{t[k]:.1f}' for k in ("p50","p95","p99")],f'{t["over_packet_period"]}/{t["n"]}'])
    return table(["组","维度","投影","第五步","腕差","近距","最小","P50","P95","P99","超时"],rows)
def pairs(s,tests):
    a=[]
    for k in tests:
        r=s["tests"][k]
        votes="—" if "+" in k else f'{r["votes"]["wins"]}/{r["votes"]["losses"]}'
        a.append([k,votes,f'{r["wins"]}/{r["losses"]}/{r["ties"]}',f'{r["delta"]*100:+.1f}',
            "[%+.1f, %+.1f]"%tuple(100*x for x in r["ci"]),f'{r["p"]:.6f}',f'{r["holm"]:.6f}'])
    return table(["差值","新增/损失","根胜/负/平","百分点","单项 95% 区间","p","Holm p"],a)
def panels(dev,main,groups,tests):
    a=result(dev)
    b=result(main)
    dg=DG if dev==DEV else HG
    out=dict(development=outcomes(a,dg),final=outcomes(b,groups),tests=pairs(b["statistics"],tests),
             devops=ops(a,dg),operations=ops(b,groups))
    if main==PAIR:
        from close129 import audit
        snap=audit(load(BASE/"close129.json"),a)
        out["snapshot"]=table(["组","同输入包","闭合拍","第五步","偏离参考"],[
           [g,len(snap),*[num(v) for v in np.median([s[g] for s in snap],axis=0)]]
           for g in ("Reference","R12","Direct",*LOW)])
        out.update(low())
        out.update(oldyellow=yellow(result(SCENE)["rows"],PG))
        for k,r,g in (("dev",a,dg),("main",b,groups)):
            y=[u for panel in r["records"] for u in panel["yellow"]]
            out[k+"yellow"]=yellow(y,g)
            out[k+"errors"]=diagnose(y,g)
        main_rows=[y for block in b["records"] for y in block["yellow"]]
        empty=Counter(u["seed"] for u in main_rows if u["status"]=="empty" and u["group"] in LOW)
        out["concentration"]=table(["布局","五组空抓","其中 I11"],[[k,v,sum(u["status"]=="empty" and u["group"]=="I11" and u["seed"]==k for u in main_rows)]
                             for k,v in sorted(empty.items(),key=lambda a:(-a[1],a[0]))])
        failed=[]
        for r in sorted(main_rows,key=lambda x:(x["seed"],x["training"])):
            if r["group"]!="I11" or r["status"]!="empty":
                continue
            ref,raw,issued,actual=[r[k][2]*1000 for k in ("ref","requested","sent","actual")]
            center=actual-r["vertical"]
            np.testing.assert_allclose(raw-ref,1000*r["residual"][2],atol=1.e-6)
            failed.append([r["seed"],r["training"],r["closed"],*[f"{x:.2f}" for x in
                        (ref-center,raw-ref,raw-center,issued-center,actual-issued,actual-center,r["miss"])]])
        out["failures"]=table(["布局","种子","闭合步","参考高度","残差","合成高度","实发高度","跟踪差","实测高度","水平距离"],failed)
        out["prefix"]=table(["组","手位","物体","实发","连杆","视觉","匹配根"],[
            [g,*[f'{a["match"]["groups"][g]["maxima"][k]:.3g}' for k in ("arm","objects","commands","links","views")],
             sum(a["match"]["groups"][g]["match"])] for g in dg])
    return out

def planning():
    x=result(HIGH)
    pred=[]
    impact=[]
    for name in ("H0","HJ","NoAction"):
        v=[x[str(s)]["predictions"][name] for s in SEEDS]
        pred.append([name,v[0]["n"],v[0]["successes"],v[0]["closed_losses"],
            *[num(mean(i[k] for i in v)) for k in ("brier","risk_brier","cost_mae_mm")],
            *[num(mean(i[k]["rel_mm"] for i in v)) for k in ("h5","h20")]])
    for model in ("BC","I11"):
        for mode in x["3072"]["actions"][model]:
            v=[x[str(s)]["actions"][model][mode] for s in SEEDS]
            impact.append([model,mode,str(sum(r["changed_choices"] for r in v))+"/"+str(sum(r["n"] for r in v)),
                        *[num(mean(i[k] for i in v)) for k in ("mm","delta_mm","delta5_mm","from_default_mm")]])
    def online(r):
        a=[]
        for g in HG:
            rows=[b["planning"] for b in r["records"] if b["rows"][0]["group"]==g]
            choices=np.sum([i["choices"] for i in rows],axis=0)
            assert choices.sum()==sum(i["n"] for i in rows)
            a.append([g,sum(choices),"/".join(map(str,choices)),*[num(mean(i[k] for i in rows))
                     for k in ("goal_change","changed_mm","fifth_mm")]])
        return table(["组","有效臂包","候选 0 至 8 的次数","目标变化","五步变化","第五步变化"],a)
    return dict(pred=table(["规划","臂包","成功","分离","成功 Brier","风险 Brier","代价 MAE","5 步","20 步"],pred),
        impact=table(["低层","模式","选择改变","位置误差","对 HJ","第五步对 HJ","对默认"],impact),
        devact=online(result(HDEV)),newact=online(result(HPAIR)))

def joint():
    v=result(MT)
    tasks=("blocks","fruit","buttons")
    fit=[]
    tests=[]
    for n,panel in v["means"].items():
        for g,obs in panel.items():
            fit.append([n,g,*[num(obs[k]["xyz_mm"]) for k in tasks],num(obs["macro_mm"]),num(obs["worst_mm"])])
    for k,item in v["tests"].items():
        tests.append([k,item["lower"],item["higher"],num(item["delta_mm"]),
          "[%+.3f, %+.3f]"%tuple(item["ci"]),f'{item["p"]:.6f}',f'{item["holm"]:.6f}'])
    drift=[]
    for k,a in v["continual"].items():
        drift.append([k,num(a["source_mm"]),num(a["mid_mm"]["blocks"]),num(a["mid_mm"]["fruit"]),
            *[num(a["final_mm"][t]) for t in tasks],num(a["block_drift_mm"]),num(a["fruit_drift_mm"])])
    return dict(fit=table(["目标示范","模型","积木","水果","按钮","三项均值","最差"],fit),
        tests=table(["数量、比较及任务","降低","升高","差值","单项 95% 区间","p","Holm p"],tests),
        drift=table(["组","初始积木","加水果后积木","加水果后水果","最终积木","最终水果","最终按钮","积木退化","水果退化"],drift))

def evidence(names):
    rows=[]
    for name in names:
        d=RUNS/"research"/name
        p=load(d/"plan.json")["plan"]
        sec=p["budget"].get("gpu_seconds",0)
        t=next((t for t in p["tasks"] if "gpu_seconds" in t["cost"]),None)
        if t:
            cards=({FIT:3,MT:1,HIGH:2,ROOTS:2}).get(name,3)
            ev=load(d/"events.json")
            k=1+p["tasks"].index(t)
            elapsed=(datetime.fromisoformat(ev[k]["at"])-datetime.fromisoformat(ev[k-1]["at"])).total_seconds()*cards
        else:elapsed=0.
        rows.append([name,p["budget"].get("updates",0),p["budget"].get("episodes",0),sec,f"{elapsed:.1f}",
                     "`"+digest(d/"plan.json")+"`"])
    return table(["记录","更新","局","卡秒上限","估计卡秒","冻结 SHA-256"],rows)

def transfer(source):
    records=sorted(source["records"],key=lambda b:(("sort_blocks","fruits_to_basket","buttons_contact").index(b["rows"][0]["task"]),b["rows"][0]["group"]))
    rows=[]
    detail=[]
    action=[]
    for b in records:
        a=b["rows"]
        g=a[0]["group"]
        task=a[0]["task"]
        name={"sort_blocks":"积木","fruits_to_basket":"水果","buttons_contact":"按钮"}[task]
        v=source["summary"][task][g]
        rows.append([name,g,v["n"],*[v[k] for k in ("native_any","dropped","native","proxy_raw","proxy","home","near")]])
        if name=="积木":
            detail.append([name,g,*[sum(sum(x["transfers"].values()) for x in a),sum(x["stable"] for x in a)],"—","—"])
        if name=="水果":
            targets=[x for r in a for x in r["targets"].values()]
            detail.append([name,g,*[str(sum(x[k] for x in targets))+"/"+str(len(targets)) for k in ("held","stable","pass_proxy")],
                           sum(any(x["distractors"].values()) for x in a)])
        if name=="按钮":
            detail.append([name,g,sum(x["touched"] for x in a),sum(x["contact_all"] for x in a),
                           sum(bool(x["repeats"]) for x in a),sum(x["overlap"] for x in a)])
        action.append([name,g,v["edits"],v["fifth"],num(v["tracking_mm"]),f'{min(x["min_mm"] for x in a):.1f}',
                       *[f"{t:.1f}" for t in b["latency_ms"]],b["over_budget"]])
    return (table(["任务","组","局","命中","掉落","先命中","原代理","最终代理","回家","近距"],rows),
            table(["组","搬运块数","放稳块数"],[r[1:4] for r in detail if r[0]=="积木"]),
            table(["组","持有","稳定入篮","完整单果","干扰入篮局"],[r[1:] for r in detail if r[0]=="水果"]),
            table(["组","接触键数","三键全接触局","重复局","重叠局"],[r[1:] for r in detail if r[0]=="按钮"]),
            table(["任务","组","投影","第五步","跟踪","最小","P50","P95","P99","超时"],action))

def report_tables():
    t=panels(DEV,PAIR,PG,LOWTEST)
    t["runs"]=evidence([SCENE,FIT,DEV,ROOTS,PAIR])
    h=panels(HDEV,HPAIR,HG,HIGHTEST)
    h.update(planning(),runs=evidence([HIGH,HDEV,HPAIR]))
    m=joint()
    for key,id_ in (("dev",MDEV),("main",MPAIR)):
        for name,v in zip(("online","blocks","fruit","buttons","ops"),transfer(result(id_))):
            m[key+name]=v
    from path129 import audit,FLAGS
    aux=load(BASE/"path129.json")
    audit(aux,result(MDEV),result(MPAIR))
    protection=[]
    for run in (MDEV,MPAIR):
        for panel in result(run)["records"]:
            a=aux["records"][panel["job"]]
            row=panel["rows"][0]
            task={"sort_blocks":"积木","fruits_to_basket":"水果","buttons_contact":"按钮"}[row["task"]]
            protection.append(["先导" if run==MDEV else "正式",task,row["group"],
                               *[sum(r["flags"][k] for r in a) for k in FLAGS],
                               f'{median(r["closest"] for r in a):.1f}',sum(r["jaw"]<3.2 for r in a)])
    m["protect"]=table(["阶段","任务","组","速度","角度","开度","边界","间距","最接近","闭合局"],protection)
    import grip129
    grip=load(BASE/"grip129.json")
    assert grip["source"]==digest(Path(grip129.__file__))
    assert set(aux["records"])==set(grip["records"])
    ranges=[]
    for label,run in (("先导",MDEV),("正式",MPAIR)):
        for panel in result(run)["records"]:
            u=grip["records"][panel["job"]]
            assert u["total"]==11400 and 0<=u["below"]<=u["before"]<=u["total"]
            assert 0<=u["after"]<=u["total"]
            row=panel["rows"][0]
            task={"sort_blocks":"积木","fruits_to_basket":"水果","buttons_contact":"按钮"}[row["task"]]
            ranges.append([label,task,row["group"],u["total"],u["below"],u["before"],u["after"],
                            num(u["median"]),num(u["new_median"])])
    ranges.append(["全量","三项","合计",*[sum(r[i] for r in ranges) for i in range(3,7)],"—","—"])
    m["ranges"]=table(["阶段","任务","组","读数","原负值","原越界","四点越界","原中位","四点中位"],ranges)
    spread=[]
    for task,models in result(MPAIR)["summary"].items():
        a=[b["rows"] for b in result(MPAIR)["records"] if b["rows"][0]["task"]==task]
        assert len(a)==len(models)==4
        shifts=[]
        for group in zip(*a,strict=True):
            assert len({b["seed"] for b in group})==1
            z=[b["settled"] for b in group]
            assert all(v and v.keys()==z[0].keys() for v in z)
            shifts.append(max(np.linalg.norm(np.subtract(v[k],w[k]))*1000 for v in z for w in z for k in v))
        spread.append([task,len(shifts),sum(x<.001 for x in shifts),num(max(shifts))])
    m["spread"]=table(["场景","布局","平移差小于 0.001 毫米","最大差毫米"],spread)
    m["runs"]=evidence([MT,MDEV,MPAIR])
    return t,h,m

def chart(d):
    f=Figure(1150,809,"哪一步限制了三色分拣？","每行 20 个新布局 × 2 个训练种子。黄块搬运只检查单块，整局要求三色均搬运、放稳脱手并撤回。")
    f.data=[v.replace("V0.5.5","V0.5.6  /  V0.6") for v in f.data]
    for left,header in ((32,"低层控制"),(292,"黄块搬运"),(715,"整局成功")):
        f.text(left,166,header,18,INK,650)
    for part,(id_,groups,base) in enumerate(((PAIR,PG,188),(HPAIR,HG,601))):
        data=result(id_)
        if part:
            f.text(32,578,"高低层搭配",18,INK,650)
        for i,g in enumerate(groups):
            name={"A":"A   H0 + BC","B":"B   HJ + BC","C":"C   H0 + I11","D":"D   HJ + I11"}.get(g,g)
            y=base+i*44
            f.text(32,y+17,name,17,INK,600)
            a=[r for b in data["records"] for r in b["rows"] if r["group"]==g]
            assert len(a)==40
            for count,x,color in ((sum(r["pieces"]["yellow"]["event"] for r in a),292,"#bb7925"),
                                    (data["statistics"]["counts"][g]["event"],715,ACCENT)):
                f.box(x,y,290,21,"#e9eef2",3)
                if count:f.box(x,y,290*count/40,21,color,3)
                f.text(x+303,y+17,f"{count}/40",17,INK,650)
    f.save(d/FIG)

def validate(d,items):
    contents=report_tables()
    chart(d)
    assert digest(d/FIG)==digest(DOCS[0].parent/FIG)
    schedules={run: load(RUNS/"research"/run/"plan.json")["plan"] for run in ALL}
    cfg=schedules[SCENE]["campaign"]["budget_policy"]
    assert all(p["campaign"]["budget_policy"]==cfg for p in schedules.values())
    assert sum(p["budget"].get("episodes",0) for p in schedules.values())==750
    assert sum(p["budget"].get("updates",0) for p in schedules.values())==23400
    assert result(PAIR)["statistics"]["seeds"]==result(HPAIR)["statistics"]["seeds"]
    for key in ("close129","path129","grip129"):
        assert (BASE/(key+".json")).is_file()
    save(d/"diagnostics.json",{key:digest(BASE/(key+".json")) for key in ("close129","path129","grip129")})
    raster(d/FIG,d/"paired.png")
    save(d/"images.json",dict(images=[dict(path="paired.png",width=1150,height=809)]))
    items.append(("figure","media",d/"images.json"))
    requirements=[["400 局","80 局","320 局",FIG,"I11","黄块"],["200 局","40 局","160 局","H0","H-JEPA"],["150 局","30 局","120 局","MT3","触发"]]
    for md,blocks,required in zip(DOCS,contents,requirements):
        body=md.read_text(encoding="utf8")
        for k,part in blocks.items():
            assert part in body,(md,k)
        assert body.count("\n| ")==sum(("\n"+v).count("\n| ") for v in blocks.values()),md
        path=d/(md.stem+".json")
        save(path,dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
            required=required+["Holm","下一步","盲测","固定"],forbidden=["TODO","@@"])))
        items.append((md.stem,"content",path))
    save(d/"published.json",{p.name:digest(p) for p in (*DOCS,DOCS[0].parent/FIG)})
