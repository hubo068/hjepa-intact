"""Offline tables, charts and cross-run receipts. Original scores remain unchanged."""
import os
from pathlib import Path
import numpy as np
from panel66 import Figure,ACCENT,INK,LIGHT
from science_delivery import digest,load,save,raster
from plots86 import slate86
from review88 import BASE,RUNS,ALL,ROOT,result

DOC=ROOT/"reports/v0.5.6"
PILOT=ROOT/"reports/v0.6"
MAIN="v056_confirm82"
ADD="v056_expand89"
CTRL="v056_control85"
MOTION="v056_motion84"
TRANSFER="v056_transfer83"
HJ="v06_hjepa86"
NEW=["Ref25","Command","Hand","Center","Event25","Event0","PriorEvent","I00Event","BCEvent","Only25","Refresh"]
OLD=["FFF","FSF","FFS","SSS","SFS","SSF","Latent","Inv","Fwd"]
C=("red","yellow","green")


def table(head,rows):
    def fmt(fields):
        assert len(fields)==len(head)
        return "| "+" | ".join(map(str,fields))+" |"
    return "\n".join([fmt(head),fmt(["---"]*len(head))]+[fmt(row) for row in rows])


def plot(stats,d):
    f=Figure(1110,468,"前向联合监督能否提高整局成功率？","70 个新根布局，每个布局用五个训练种子配对。横向为 Fwd 减去对照的百分点。")
    f.data=[s.replace("V0.5.5    /    SORT_BLOCKS","V0.5.6    /    SORT_BLOCKS") for s in f.data]
    def pos(pp):
        return 544+pp*6.8
    for v in (-40,-20,0,20,40):
        x=pos(v)
        f.box(x,166,2,207,"#738493" if not v else "#deeaef")
        f.text(x,156,f"{v:+}" if v else "0",15,LIGHT,400,"middle")
    for i,family in enumerate((stats["tests"],stats["descriptive"]["event"])):
        for j,k in enumerate(("Fwd-I00","Fwd-BC")):
            r=family[k]
            lo,hi=np.asarray(r["ci"])*100
            x=r["delta"]*100
            assert -43<=lo<=x<=hi<=43
            y=198+107*i+44*j
            color=(ACCENT,"#476491")[i]
            f.text(32,y+6,("主指标" if i==0 else "事件")+"    "+k.replace("-"," − "),17,color,700)
            f.box(pos(lo),y-2,pos(hi)-pos(lo),4,color,2)
            f.box(pos(x)-7,y-7,14,14,color,7)
            f.text(870,y+6,f"{x:+.1f}  [{lo:+.1f}, {hi:+.1f}]",18,INK,600)
    f.text(32,421,"线段为逐项 95% 布局重抽样区间。主指标沿用交接窗口，事件指标独立扫描连续抓搬。",17,LIGHT)
    f.save(d/"V056_pairs.svg")


def primary(d):
    s=result(ADD)["pooled"]
    assert s["layouts"]==70 and s["pairs"]==350
    plot(s,d)
    groups=["BC","I00","Fwd"]
    counts=table(["方法","原生","末态","交接（主）","连续事件","种子 721 至 725 各自交接成功数 / 70"],
      [[g,*[s["counts"][g][m] for m in ("native","passed","bridge","event")],
        "、".join(str(s["by_training"][str(t)]["counts"][g]["bridge"]) for t in s["training"])] for g in groups])
    comparisons=[]
    for title,tests in (("交接",s["tests"]),("事件",s["descriptive"]["event"])):
        for key in ("Fwd-I00","Fwd-BC"):
            t=tests[key]
            a,b=t["ci"]
            comparisons.append([title,key,f'{t["votes"]["wins"]}/{t["votes"]["losses"]}',
              f'{t["wins"]}/{t["losses"]}/{t["ties"]}',f'{100*t["delta"]:+.1f} [{100*a:+.1f}, {100*b:+.1f}]',
              f'{t["p"]:.4f}',f'{t["holm"]:.4f}'])
    return counts,table(["判据","差值","局增/失","布局增/失/平","百分点 [95% 区间]","双侧 p","Holm p"],comparisons)


def collect(name):
    res=result(name)
    jobs=res["records"]
    records=list(jobs.values()) if isinstance(jobs,dict) else jobs
    if name==MAIN:
        records+=result(ADD)["records"]
    allrows={}
    for batch in records:
        key=batch["rows"][0]["group"]
        allrows.setdefault(key,[]).extend(batch["rows"])
    return records,allrows


def counts85(groups,data):
    def line(name):
        rows=data[name]
        assert len(rows)==10
        total=[sum(r[key] for r in rows) for key in ("event","bridge","passed","native","home")]
        pieces=[sum(r["pieces"][c]["event"] and r["pieces"][c]["passed"] for r in rows) for c in C]
        bad=[sum(r["pieces"][c][k] for r in rows for c in C) for k in ("empty","slip")]
        return [name,*total,"/".join(map(str,pieces)),*bad]
    return table(["组别","连续事件","交接","末态","原生","回家","红/黄/绿","窗内抓空","闭爪滑落"],map(line,groups))


def pairing():
    rec,rows=collect(CTRL)
    pairs=[]
    for key,m in result(CTRL)["prefix"].items():
        a,b=key.split("-")
        assert [r["seed"] for r in rows[a]]==[r["seed"] for r in rows[b]]
        subset=np.asarray(m["exact"])
        def sums(mode,mask):
            def ok(r):
                p=r["pieces"][m["color"]]
                return r["event"] if mode==2 else p["passed"] and (not mode or p["event"])
            return " / ".join(str(sum(ok(r) for r,x in zip(rows[g],mask) if x)) for g in (a,b))
        pairs.append([key,"黄" if m["color"]=="yellow" else "绿",sum(subset),
                      sums(0,[1]*10),sums(1,[1]*10),sums(2,[1]*10),sums(1,subset) if subset.any() else "无"])
    return table(["前组与后组","切换","前缀相同","放稳","抓搬且放稳","整局事件","同前缀抓搬且放稳"],pairs)


def tracking(name,groups):
    rec,rows=collect(name)
    details=[]
    for g in groups:
        x=rows[g]
        n=len(x)
        latency=np.asarray([v for r in rec if r["rows"][0]["group"]==g for v in r["latency_ms"]])
        assert len(latency)==114*n//10
        def pct(k,m):
            return f"{100*sum(r[k] for r in x)/n/m:.2f}"
        details.append([g,pct("edits",7980),pct("edit_fifth",1596),f'{np.mean([r["wrist_gap"] for r in x]):.1f}',
                        f'{min(r["min_mm"] for r in x):.1f}',"/".join(f"{v:.1f}" for v in np.percentile(latency,[50,95,99])),
                        f"{int((latency>1000/6).sum())}/{len(latency)}"])
    return table(["组别","投影 %","第五步 %","跟踪 mm","最小间距 mm","耗时 P50/95/99 ms","超包周期"],details)


def closure(name,groups):
    b=load(BASE/(name+".trace.json"))["batches"]
    if name==MAIN:
        b.update(load(BASE/(ADD+".trace.json"))["batches"])
    allrows=[r for data in b.values() for r in data["rows"]]
    out=[]
    for g in groups:
        rr=[r for r in allrows if r["group"]==g]
        closed=[r for r in rr if "miss" in r]
        def med(k):
            return f"{np.median([r[k] for r in closed]):.1f}" if closed else "无"
        out.append([g,sum(r["target"] for r in rr),len(closed),*[med(k) for k in
                ("delay","initial","stale","offset","guard","track","miss","vertical")]])
    return table(["组别","有目标","闭爪","步数","初定位","闭时目标","提案偏离","投影","跟踪","手物","高差"],out)


def train_table():
    fit=result(MOTION,"fit")
    report=result(MOTION)
    records=result(CTRL)["records"]
    data=[]
    for k in NEW[:9]:
        r=fit[k]
        for e in r["gradients"]:
            g=e["gradients"]
            assert g["actor"]>0 and (g["forward"]>0)==(g["objects"]>0)==(r["method"]=="Fwd")
            assert g.get("inverse",0)==0
        a=records[k]
        data.append([k,f'{report[k]["offline"]["xyz_mm"]:.3f}',a["progress_change"],a["skill_change"],
                     a["rollback"],"/".join(map(str,a["mismatch"]))])
    return table(["策略","离线 mm","改进度","改技能","技能回退","重算差异 进度/技能"],data)


def generate(d):
    tables=list(primary(d))
    _,rows=collect(CTRL)
    tables.extend([counts85(NEW,rows),counts85(OLD,rows),pairing(),train_table()])
    for name,groups in [(MAIN,["BC","I00","Fwd"]),(CTRL,NEW+OLD)]:
        tables.extend([closure(name,groups),tracking(name,groups)])
    tables.append(table(["运行","冻结 SHA-256","本次分配"],[[n,digest(RUNS/"research"/n/"plan.json"),
                   budget] for n,budget in zip(ALL,["20 起点","300 局","9,600 更新","200 局","17,280 更新","3,300 更新","50 起点","750 局"])]))
    tables.append(table(["分批","布局","BC 交接","I00 交接","Fwd 交接"],
          [[n,k,*[str(result(n)["statistics"]["counts"][g]["bridge"])+"/"+str(k*5)
                        for g in ("BC","I00","Fwd")]] for n,k in [(MAIN,20),(ADD,50)]]))
    raw,x=collect(MAIN)
    by_method=[]
    for k in ("BC","I00","Fwd"):
        rows=x[k]
        val=[r["offline"]["xyz_mm"] for r in result(MAIN,"fit")["locked"].values() if r["spec"][1]==k]
        assert len(val)==5 and len(rows)==350
        def per_color(key):
            def score(p):
                return p[key] if key else p["passed"] and p["event"]
            return "/".join(str(sum(score(r["pieces"][c]) for r in rows)) for c in C)
        by_method.append([k,f"{np.mean(val):.3f}",per_color(None),per_color("empty"),per_color("slip"),
                       sum(r["home"] for r in rows),sum(r["count"]==3 and not r["home"] for r in rows)])
    tables.append(table(["方法","离线 mm","抓搬且放稳","窗内抓空","闭爪滑落","回家","仅缺回家"],by_method))
    check=load(BASE/(CTRL+".drift.json"))
    assert check["script"]==digest(Path(__file__).with_name("drift89.py"))
    assert check["source"]==digest(RUNS/"research"/CTRL/"attempts/verify/1/out/result.json")
    assert len(check["first"])==4
    for change in check["first"].values():
        for k,t in dict(arm=26,objects=21,commands=26,raw=2,views=2,sent=2).items():
            assert change[k]==[t]*10
    steps=["20","35","50","65","80","85"]
    tables.append(table(["组别"]+steps,[[k,*[f"{np.median(x[t]):.1f}" for t in steps]]
                              for k,x in check["red"].items()]))
    return tables


def transfer_plot(d):
    x=load(RUNS/TRANSFER/"summary83.json")
    f=Figure(1100,513,"复习旧任务能减少遗忘，也会改变新任务误差",
             "Split，每个新任务 6 条真机示范。条长表示双手位置平均误差（毫米），越短越好。")
    f.data=[s.replace("V0.5.5    /    SORT_BLOCKS","V0.5.6    /    OFFLINE TRANSFER") for s in f.data]
    for j,(t,title) in enumerate(zip(("blocks","fruit","buttons"),("积木","水果","按钮"))):
        left=126+310*j
        f.text(left,178,title,20,INK,700)
        for i,(a,label,color) in enumerate(zip(("Sequential","Replay","Joint"),("顺序","回放","联合"),("#6c7d92",ACCENT,"#35609c"))):
            y=233+70*i
            r=x["continual"]["Split_6_"+a]
            err=r["stages_mm"]["6_"+a][t]
            assert 0<err<10
            if not j:
                f.text(30,y,label,19,color,700)
            f.box(left,y-19,230,19,"#e5edf2",3)
            f.box(left,y-19,23*err,19,color,3)
            f.text(left+235,y,f"{err:.2f}",18,color,700)
    f.text(30,433,"回放与联合使用的训练窗口总集合相同。顺序组最后一段只练按钮。",17,LIGHT)
    f.text(30,468,"每任务 12 条验证轨迹，两次训练取均值。全图为离线误差，不代表仿真或真机成功率。",17,LIGHT)
    f.save(d/"V056_transfer.svg")


def validate(d,items):
    summary=load(RUNS/HJ/"summary86.json")
    claim=slate86(summary,load(RUNS/HJ/"retrospective.json"),d)
    tables=generate(d)
    old=load(RUNS/"research"/MAIN/"plan.json")["files"]
    assert old["runs/research/v056_anchor81/plan.json"]==digest(RUNS/"research/v056_anchor81/plan.json")
    extra=load(RUNS/"research"/ADD/"plan.json")
    assert extra["plan"]["campaign"]["pooled"]==load(RUNS/"research/v056_anchor89/plan.json")["plan"]["campaign"]["pooled"]
    assert extra["files"]["runs/research/v056_anchor89/plan.json"]==digest(RUNS/"research/v056_anchor89/plan.json")
    assert extra["files"]["runs/research/v056_confirm82/attempts/verify/1/out/result.json"]==digest(RUNS/"research/v056_confirm82/attempts/verify/1/out/result.json")
    files=load(RUNS/"research"/CTRL/"plan.json")["files"]
    assert files["runs/research/v056_motion84/plan.json"]==digest(RUNS/"research/v056_motion84/plan.json")
    assert len({load(RUNS/"research"/n/"plan.json")["files"]["artifacts/v01/split.json"] for n in ALL})==1
    for n in (MAIN,ADD):
        assert all(max(r["first"].values())==0. for r in result(n)["records"])
    observer=result(MOTION,"pilot")
    control=result(CTRL)
    assert all(max(r.values())==0 for r in control["first_max"].values())
    assert not any(any(r["exact"]) for r in control["prefix"].values())
    assert control["records"]["Refresh"]["refresh"]==48
    assert observer["examples"]==8952 and observer["counts"]["corrections"]==3444
    assert observer["dev"]==dict(active=1620,fp=65,held=507,phase=1439,skill=1570,tp=503)
    for k,r in result(MOTION,"fit").items():
        assert files["weights/v056_motion84/"+k+".pt"]==r["sha"]
    transfer_plot(d)
    chart="V056_transfer.svg"
    assert digest(d/chart)==digest(DOC/chart) and chart in (DOC/'V056.md').read_text(encoding='utf8')
    raster(d/chart,d/'transfer.png')
    images=[dict(path='transfer.png',width=1100,height=513)]
    for label,doc,base,name,plot_id,w,h in (("main",DOC,"V056",TRANSFER,"pairs",1110,468),
                                        ("pilot",PILOT,"V06_pilot",HJ,"rank",1070,489)):
        md=doc/(base+".md")
        contents=md.read_text(encoding="utf8")
        blocks=[(d/(name+".md")).read_text(encoding="utf8").strip()]
        blocks+=tables if label=="main" else [claim]
        for part in blocks:
            assert part in contents,part[:160]
        filename=base+"_"+plot_id+".svg"
        assert digest(d/filename)==digest(doc/filename)
        png=d/(plot_id+".png")
        raster(d/filename,png)
        images.append(dict(path=png.name,width=w,height=h))
        config=d/(label+"_content.json")
        save(config,dict(text=dict(file=os.path.relpath(md,d),count="trim",max=100000,
             required=["Holm","下一步","未启用 45 条最终盲测",filename]+
                      (["300 局","750 局","1,050 局","200 局","闭爪","17,280"] if label=="main" else ["45/50","44/50","21/50","22/50","89522511"]),
             forbidden=["TODO","@@"])))
        items.append((label+"_text","content",config))
        save(d/(base+"_checked.json"),{p.name:digest(p) for p in (md,doc/filename)})
    save(d/"images.json",dict(images=images))
    items.append(("figures","media",d/"images.json"))


if __name__=="__main__":
    for i,txt in enumerate(generate(BASE)):
        (BASE/f"table{i}.md").write_text(txt,encoding="utf8")
