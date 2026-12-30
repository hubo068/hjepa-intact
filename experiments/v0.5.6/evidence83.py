"""Read-only independent cross-check and Chinese tables for summary83.json.

No imports from the trainer. Values come from per-seed, per-episode records.
The upstream checkpoint replay is still necessary to establish their origin.
"""
import random

import numpy as np


_METHODS = ("BC", "I00", "Latent", "Split")
_SEEDS = (8301, 8302)
_TASKS = ("blocks", "fruit", "buttons")
_NAMES = ("积木", "水果", "按钮")
_MODES = ("Scratch", "ResetActor", "Transfer")
_REGIMES = {"Sequential":"顺序", "Replay":"回放", "Joint":"联合"}
_SUBSETS = ("down", "up", "horizontal", "close", "open", "turn")


def _require(condition, key):
    if not condition:
        raise ValueError(f"transfer83 evidence mismatch: {key}")


def _same(got, expected, key):
    if isinstance(expected, dict):
        _require(isinstance(got,dict) and set(got)==set(expected), key)
        for name,value in expected.items():
            _same(got[name],value,key+"/"+str(name))
    elif expected is None:
        _require(got is None, key)
    else:
        a,b = np.asarray(got),np.asarray(expected)
        _require(a.shape==b.shape and a.dtype.kind in "iuf" and np.isfinite(a).all()
                 and np.allclose(a,b,atol=1e-9,rtol=0),key)


def _roots(task):
    """Regenerate the frozen selection using IDs only, without opening any trajectory."""
    train,valid,total,seed = ((361,45,451,20261226),(515,65,645,620501),(430,54,538,620502))[task]
    ids = list(range(total))
    random.Random(seed).shuffle(ids)
    rng = random.Random(620510+task)
    def bins(idx):
        return [sorted(i for i in idx if (6*i)//total==b) for b in range(6)]
    dev = [sorted(rng.sample(pool,8)) for pool in bins(ids[:train])]
    val = [i for pool in bins(ids[train:train+valid]) for i in rng.sample(pool,2)]
    six = np.random.default_rng(75019)
    return {"6":sorted(int(six.choice(pool,size=1,replace=False)[0]) for pool in dev),
            "48":sorted(sum(dev,[])), "val":sorted(val)}


def _jobs():
    # Per-shard sample counts in canonical task order. One source, 11 jobs per shot count.
    yield "source", None, [4320,0,0], "source"
    for n in (6,48):
        for t,samples in (("fruit",[0,2160,0]),("buttons",[0,0,2160])):
            for mode in _MODES:
                yield f"{n}_{t}_{mode}", None if mode=="Scratch" else "source", samples, f"{n}_{t}"
        yield f"{n}_Sequential", f"{n}_fruit_Transfer", [0,0,2160], f"{n}_buttons"
        for regime,a,b in (("Replay",[720,1440,0],[360,360,1440]),("Joint",[540,900,720],[540,900,720])):
            key = f"{n}_{regime}"
            yield key+"_mid", "source", a, key+"_mid"
            yield key, key+"_mid", b, key


def _read(summary):
    plan,records = summary["plan"],summary["details"]
    roots = {t:_roots(i) for i,t in enumerate(_TASKS)}
    _require(plan["roots"]==roots and plan["tasks"]==list(_TASKS) and plan["seeds"]==list(_SEEDS)
             and plan["methods"]==list(_METHODS) and plan["shots"]==[6,48] and plan["batch"]==24
             and plan["steps"]==dict(source=180,adaptation_stage=90)
             and len(records)==plan["jobs"]==184 and plan["updates"]==17280,"frozen design")
    means,windows,arrays,draws,starts = {},{},{},{},{}
    steps = 0
    for method in _METHODS:
        for stage,parent,samples,draw in _jobs():
            panel = method+"_"+stage
            rows = []
            for seed in _SEEDS:
                key = f"{method}_{seed}_{stage}"
                r = records[key]
                _require((r["method"],r["seed"],r["stage"],r["parent"],r["samples"])==
                         (method,seed,stage,parent,samples) and r["updates"]*24==sum(samples)
                         and set(r["scores"])==set(_TASKS),key)
                _require(draws.setdefault((seed,draw),r["draw"])==r["draw"],"unmatched samples "+key)
                steps += r["updates"]
                before = r["actor_before"]
                if not parent or stage.endswith("_ResetActor"):
                    token = (seed,stage=="source",method=="BC")
                    _require(starts.setdefault(token,before)==before,"initialization "+key)
                else:
                    _require(before==records[f"{method}_{seed}_{parent}"]["actor_after"],"parent "+key)
                active = {"actor","encoder","goal","action_encoder"}
                if method in ("Latent","Split"):
                    active.add("forward")
                if method=="Split":
                    active.add("inverse")
                _require(before!=r["actor_after"] and set(r["gradient"])==active and
                         all(np.isfinite(g) and g>0 for g in r["gradient"].values()),"training path "+key)
                rows.append(r["scores"])
            means[panel] = {}
            for t in _TASKS:
                scores = [row[t] for row in rows]
                for s in scores:
                    _require(s["episodes"]==roots[t]["val"] and s["windows"]>=12
                             and windows.setdefault(t,s["windows"])==s["windows"]
                             and set(s["skills"])==set(_SUBSETS),panel+"/"+t)
                v = means[panel][t] = dict(windows=windows[t],tracks=12,skills={})
                for metric in ("xyz_mm","end_mm","angle_deg","jaw"):
                    a = np.array([s[metric] for s in scores],dtype=float)
                    _require(a.shape==(2,12) and np.isfinite(a).all() and (a>=0).all(),panel+"/"+metric)
                    v[metric] = float(a.mean(axis=0).mean())
                    if metric=="xyz_mm":
                        arrays[panel,t] = a
                        v["seeds"] = a.mean(axis=1)
                for name in _SUBSETS:
                    slices = [s["skills"][name] for s in scores]
                    count = slices[0]["n"]
                    _require(count==slices[1]["n"] and 0<=count<=2*windows[t],name)
                    target = v["skills"][name] = dict(n=count)
                    for metric in ("xyz_mm","jaw"):
                        vals = [s[metric] for s in slices]
                        _require((count>0 and all(np.isfinite(x) and x>=0 for x in vals)) or
                                 (count==0 and vals==[None,None]),name)
                        target[metric] = float(np.mean(vals)) if count else None
    _require(steps==17280,"updates")
    _same(summary["means"],means,"means")
    return arrays,windows


def _statistics(arrays,summary):
    panels,continual,tests = {},{},{}
    flips = 1-2*((np.arange(4096)[:,None] >> np.arange(12)) & 1)
    boot = np.random.default_rng(83003).integers(0,12,size=(20000,12))

    def contrast(label,left,right,task):
        paired = arrays[left,task]-arrays[right,task]
        d = paired.mean(axis=0)
        null = np.sum(flips*d,axis=1)
        p = np.count_nonzero(abs(null)>=abs(d.sum())-1.e-12)/4096
        tests[label] = dict(delta_mm=float(d.mean()),seed_delta=paired.mean(axis=1),
                            ci=np.percentile(d[boot].mean(axis=1),[2.5,97.5]),
                            p=p,lower=int((d<0).sum()),higher=int((d>0).sum()))

    for m in _METHODS:
        source = m+"_source"
        for n in (6,48):
            for t in _TASKS[1:]:
                key = f"{m}_{n}_{t}"
                panel = panels[key] = {}
                for mode in _MODES:
                    label = key+"_"+mode
                    panel[mode] = dict(target_mm=arrays[label,t].mean(),blocks_mm=arrays[label,"blocks"].mean())
                    if mode!="Transfer":
                        contrast(key+"_Transfer-"+mode,key+"_Transfer",label,t)
                panel["block_forgetting_mm"] = panel["Transfer"]["blocks_mm"]-arrays[source,"blocks"].mean()
                if m in ("Latent","Split"):
                    base = {"Latent":"I00","Split":"Latent"}[m]
                    contrast(f"{n}_{t}_Transfer_{m}-{base}",key+"_Transfer",f"{base}_{n}_{t}_Transfer",t)
            for mode in _REGIMES:
                final = f"{n}_{mode}"
                key = m+"_"+final
                mid = f"{n}_fruit_Transfer" if mode=="Sequential" else final+"_mid"
                stages = {s:{t:arrays[m+"_"+s,t].mean() for t in _TASKS} for s in ("source",mid,final)}
                last = stages[final]
                continual[key] = dict(stages_mm=stages,
                    block_drift_mm=last["blocks"]-stages["source"]["blocks"],
                    fruit_drift_mm=last["fruit"]-stages[mid]["fruit"],
                    worst_mm=max(last.values()),macro_mm=sum(last.values())/3)
                if mode!="Sequential":
                    base = "Sequential" if mode=="Replay" else "Replay"
                    for t in _TASKS:
                        contrast(f"{m}_{n}_{t}_{mode}-{base}",key,f"{m}_{n}_{base}",t)
    _require(len(tests)==88,"comparison family")
    ordered = sorted(tests.values(),key=lambda x:x["p"])
    q = np.maximum.accumulate([r["p"]*(88-i) for i,r in enumerate(ordered)])
    for r,p in zip(ordered,q):
        r["holm"] = min(1.,float(p))
    for k,obj in (("panels",panels),("continual",continual),("tests",tests)):
        _same(summary[k],obj,k)
    return panels,continual,tests


def audit83(summary):
    """Return Markdown only if all reported means, pairings and tests reproduce."""
    arrays,windows = _read(summary)
    panels,continual,tests = _statistics(arrays,summary)
    rows = []
    def table(*cols):
        rows.extend(["","| "+" | ".join(cols)+" |","| "+" | ".join(["---"]+["---:"]*(len(cols)-1))+" |"])
    def line(*cols):
        rows.append("| "+" | ".join(str(x) for x in cols)+" |")
    def effect(label):
        r = tests[label]
        a,b = r["ci"]
        text = f'{r["delta_mm"]:+.3f} [{a:+.3f}, {b:+.3f}]，{r["holm"]:.4f}'
        return "**"+text+"**" if r["holm"]<.05 else text
    rows.extend([
        "### 积木预训练后，尚未适应新任务时的误差","",
        "以下五张表均为真机示范的离线预测。每项任务各有 12 条验证轨迹，按轨迹等权。"
        "每个 20 Hz 示范窗口用历史观测预测双臂未来五步，计算两只手共十个位置的平均欧氏误差，"
        "单位为毫米，越低越好。先在同一轨迹上对两个训练种子的误差取均值。"
        "三项任务的验证窗口数分别为"+"、".join(f"{name} {windows[t]:,}" for t,name in zip(_TASKS,_NAMES))+
        "，窗口和种子均不增加独立样本数。没有物理布局编号，不能确认每条轨迹来自不同场景。","",
        "每组先用 48 条积木示范训练 180 步。BC 使用另一种动作头，I00 保留 INTACT 动作头，"
        "Latent 增加下一包隐状态预测，Split 再加独立视觉逆动力学头。"
        "该离线分支没有仿真物体真值监督。动作尺度只取积木训练数据。"
        "下表的水果和按钮使用积木任务向量初始化，未做目标任务梯度更新，作为迁移前的参考。"])
    table("积木源模型","积木","水果","按钮")
    for m in _METHODS:
        line(m,*(f'{arrays[m+"_source",t].mean():.3f}' for t in _TASKS))

    rows.extend(["","### 继承动作头能否改善目标任务预测","",
        "同一目标的 6 条示范包含在 48 条中。三种初始化均训练 90 步，使用相同的目标窗口。"
        "从头组不继承源模型，重置组继承除部署动作头外的源权重，迁移组继承全部源权重。"
        "迁移减重置衡量动作头初始化的作用。积木变化为迁移后的积木误差减源模型的积木误差，正值表示遗忘。","",
        "三张差值表均用“误差差值 [95% 区间]，Holm 校正后 p 值”。负值表示前者更好。"
        "区间按 12 条配对轨迹重采样 20,000 次，未做同时区间校正。"
        "双侧检验枚举 4,096 种符号翻转，全部 88 项共同做 Holm 校正。加粗表示校正后 p 小于 0.05。"
        "区间只反映这两个训练种子下轨迹抽样的不确定性。"])
    table("模型","目标","示范","从头","重置","迁移","迁移减从头","迁移减重置","积木变化")
    for t,name in zip(_TASKS[1:],_NAMES[1:]):
        for n in (6,48):
            for m in _METHODS:
                key = f"{m}_{n}_{t}"
                r = panels[key]
                line(m,name,n,*(f'{r[k]["target_mm"]:.3f}' for k in _MODES),
                     effect(key+"_Transfer-Scratch"),effect(key+"_Transfer-ResetActor"),
                     f'{r["block_forgetting_mm"]:+.3f}')

    rows.extend(["","### 前向与逆动力学的附加作用","",
        "下表仅比较完整继承源权重的模型，每格按该目标的同一批 12 条轨迹配对。"
        "第一项检验隐状态前向监督，第二项检验已有前向监督时再加逆动力学。"
        "源训练和适应期都使用相应损失，因此无法单独归因到某一训练阶段。各组匹配更新步数与样本，计算量有差异。"])
    table("目标","示范","Latent 减 I00","Split 减 Latent")
    for t,name in zip(_TASKS[1:],_NAMES[1:]):
        for n in (6,48):
            key = f"{n}_{t}_Transfer_"
            line(name,n,effect(key+"Latent-I00"),effect(key+"Split-Latent"))

    rows.extend(["","### 先学水果再学按钮后，旧任务保留多少","",
        "三种方法均从同一积木源模型起步，各适应两段，每段 90 步，每批 24 个窗口。"
        "按积木、水果、按钮的顺序，顺序训练每批从 0/24/0 切换到 0/0/24，"
        "回放从 8/16/0 切换到 4/4/16，联合两段均为 6/10/8。"
        "两种新任务各用表中所列条数的示范。回放与联合使用相同的窗口总集合，顺序组用更多新任务窗口。","",
        "下表为最后一段结束后的误差，每个任务各 12 条验证轨迹，宏平均为三任务等权均值。"
        "积木变化相对源模型，水果变化相对第一段结束时。正值表示误差升高。"
        "顺序组可观察遗忘，回放组仍在复习旧任务，联合组始终同时学习三项，后两组的变化包含继续学习的影响。"])
    table("模型","每目标示范","方式","积木","水果","按钮","宏平均","积木变化","水果变化")
    for n in (6,48):
        for m in _METHODS:
            for mode,name in _REGIMES.items():
                r = continual[f"{m}_{n}_{mode}"]
                last = r["stages_mm"][f"{n}_{mode}"]
                line(m,n,name,*(f"{last[t]:.3f}" for t in _TASKS),f'{r["macro_mm"]:.3f}',
                     f'{r["block_drift_mm"]:+.3f}',f'{r["fruit_drift_mm"]:+.3f}')

    rows.extend(["","### 回放与联合训练如何改变三项任务的最终误差","",
        "每格比较两种训练安排在同任务 12 条轨迹上的最终误差。回放减顺序包含样本构成差异，"
        "联合减回放检验相同样本总量下改变训练顺序和混合比例的影响。上一表的积木变化、水果变化与宏平均仅作描述，未另做假设检验。"])
    table("模型","每目标示范","比较",*_NAMES)
    for n in (6,48):
        for m in _METHODS:
            for tag,name in (("Replay-Sequential","回放减顺序"),("Joint-Replay","联合减回放")):
                line(m,n,name,*(effect(f"{m}_{n}_{t}_{tag}") for t in _TASKS))
    rows.extend(["","**证据边界。** 以上从 184 份模型记录中的逐轨误差复算，共 17,280 步更新。"
        "输入含示范中的实际历史，误差不包含自主执行后的偏差累积。"
        "未由此验证水果选择与稳定入篮、按钮读卡与按序触发、真机成功率或严格零样本能力。"])
    return "\n".join(rows)+"\n"
