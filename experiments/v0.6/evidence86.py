"""Independent offline reconciliation of the frozen V0.6 pilot JSON records.

audit86(summary, dev, retrospective) returns Markdown or raises ValueError.
No torch, project trainer, file writes, network access or new evaluations.
"""
import hashlib
import itertools
import json
import random

import numpy as np

ACTORS = ("BC", "I00", "Latent", "Inv", "Blind", "Fwd", "Split", "Switch")
RANKERS = ("HJ", "H0", "NoAction", "Copy", "Permute")
NAMES = ("red", "whole_bridge", "empty_or_slip")
PARTS = {"dev":"开发", "retrospective":"回顾留出"}
SEED = 86031
SHAPE = (10,5,8)


def check(condition, key):
    if not condition:
        raise ValueError(f"V06 账本不一致，{key}")


def array(v, shape, name):
    a = np.asarray(v, dtype=np.float64)
    check(a.shape == shape and np.isfinite(a).all(),name)
    return a


def close(x, y, key, eps=1.e-8):
    a = np.asarray(x, dtype=float)
    b = array(y,a.shape,key)
    check(np.allclose(a,b,rtol=eps,atol=eps),key)


def verify_plan(summary):
    check(summary["horizons"] == [5,30,115,270], "子目标时距")
    check(summary["updates"] == 3300 and summary["train_continuations"] == 1200, "训练预算")
    fits = summary["training"]
    check(set(fits) == {"HJ","H0","NoAction"} and
          len({r["draw"] for r in fits.values()}) == 1 and
          all(r["log"][-1][0] == 1100 for r in fits.values()), "训练轮数或抽样")
    roots = random.Random(720512).sample(range(88000000,95000000),50)
    panels = [roots[i:i+10] for i in range(0,50,10)]
    random.Random(SEED).shuffle(panels)
    expect = dict(train=panels[0]+panels[1]+panels[2],dev=panels[3],retrospective=panels[4])
    check(summary["split"] == expect,"根布局划分")
    return expect


def verify_counts(labels, path, reported, name):
    for k,c in zip(NAMES,labels.sum((0,1))):
        check(c == reported[k],f"{name} {k}")
    close(float(path.mean()*1000),reported["path_mm"],name+" 路径",2.e-6)


def paired_counts(red):
    """Differences in numbers of wins per root, exact integer sign flips."""
    stats = {}
    sampling = np.random.default_rng(SEED).choice(10, size=(20000,10), replace=True)
    for k in RANKERS[1:]:
        pairs = red["HJ"].astype(int)-red[k].astype(int)
        wins = int((pairs == 1).sum())
        losses = int((pairs == -1).sum())
        diff = pairs.sum(1)
        null = [abs(sum(x*s for x,s in zip(diff,signs)))
                for signs in itertools.product((1,-1),repeat=10)]
        ci = np.percentile(diff[sampling].sum(1)/50., [2.5,97.5])
        stats["HJ-"+k] = dict(wins=wins, losses=losses, delta=(wins-losses)/50.,
                              roots=10,repeats=5,per_root=diff/5.,ci95=ci,
                              p=sum(v >= abs(diff.sum()) for v in null)/1024.)
    ordered = sorted(stats.values(),key=lambda r:r["p"])
    for i,row in enumerate(ordered):
        row["holm"] = min(1.,max((4-j)*ordered[j]["p"] for j in range(i+1)))
    return stats


def verify_part(summary, split, ledger, expected):
    m = summary[split]
    serialized = json.dumps(ledger, sort_keys=True, allow_nan=False, separators=(",",":"))
    check(hashlib.sha256(serialized.encode("utf-8")).hexdigest() == m["ledger"],split+" SHA256")
    check(ledger["roots"] == expected and ledger["repeats"] == [721,722,723,724,725]
          and ledger["methods"] == list(ACTORS),split+" 来源")
    check(set(m["archive"]) == set(ACTORS) and set(m["methods"]) == set(RANKERS)
          and set(ledger["outputs"]) == set(RANKERS),split+" 候选与策略")
    truth = array(ledger["labels"], SHAPE+(3,), "实测结果")
    check(np.isin(truth,(0.,1.)).all(),split+" 标签")
    path = array(ledger["actual_path_m"], SHAPE+(1,), "实测路径")[...,0]
    check((path>=0.).all(),"负路径")
    measured = array(ledger["measured_goals"],SHAPE+(4,4),"实测手位")
    priority = np.random.default_rng(SEED).random(SHAPE)
    close(priority, ledger["priority"],split+" 同分裁决",0.)
    totals = truth[...,0].sum(2)
    expected_counts = dict(n_roots=10,n_slates=50,n_continuations=400,
                          slates_with_variation=int(((totals>0)&(totals<8)).sum()),
                          oracle_red=int((totals>0).sum()),red_candidates=int(totals.sum()),
                          oracle_whole=int((truth[...,1].sum(2)>0).sum()))
    for k,v in expected_counts.items():
        check(m[k] == v,split+" "+k)
    for i,k in enumerate(ACTORS):
        verify_counts(truth[:,:,i],path[:,:,i],m["archive"][k],split+" "+k)
    chosen, red, logits = {}, {}, {}
    for mode in RANKERS:
        r = ledger["outputs"][mode]
        name = split+" "+mode
        s = m["methods"][mode]
        scores = logits[mode] = array(r["red_logits"],SHAPE,name+" 选择分数")
        probs = array(r["probabilities"],SHAPE+(3,),name+" 预测概率")
        check(((probs>=0.) & (probs<=1.)).all(),name+" 概率越界")
        close(np.exp(-np.logaddexp(0.,-scores)), probs[...,0],name+" 红块概率",1.e-6)
        if mode in ("NoAction","Copy"):
            check(np.ptp(scores,axis=2).max()<1.e-5,name+" 依赖候选")
        if mode == "Permute":
            close(np.roll(logits["HJ"],1,axis=2),scores,name+" 错位顺序",1.e-5)
        # Sort by raw score, then common tie priority, independently of saved index.
        idx = np.lexsort((priority,scores),axis=2)[:,:,-1]
        close(idx,r["index"],name+" 选择",0.)
        chosen[mode] = idx
        ix = (np.arange(10)[:,None],np.arange(5),idx)
        red[mode] = truth[ix][...,0]
        verify_counts(truth[ix],path[ix],s,name)
        check({k:int((idx==i).sum()) for i,k in enumerate(ACTORS)} == s["distribution"],
              name+" 选择分布")
        if mode != "HJ":
            check(int((idx!=chosen["HJ"]).sum()) == s["different_from_HJ"],name+" 换选数")
        predicted = array(r["path_m"],SHAPE+(1,),name+" 路径预测")[...,0]
        close(abs(predicted-path).mean()*1000,s["path_mae_mm"],name+" 路径误差",2.e-6)
        close(np.ptp(scores,axis=2).mean(),s["score_span"],name+" 分数范围",2.e-6)
        for c,key in enumerate(NAMES):
            close(((probs[...,c]-truth[...,c])**2).mean(),s["brier"][key],name+" "+key,2.e-6)
        err = array(r["goals"],SHAPE+(4,4),name+" 子目标预测")-measured
        xyz = np.sqrt((err[...,:3]**2).sum(-1)).reshape(400,4).mean(0)*1000.
        jaw = abs(err[...,3]).reshape(400,4).mean(0)
        close(xyz,s["subgoal_position_mm"],name+" 手位误差",4.e-6)
        close(jaw,s["subgoal_closure_mae"],name+" 闭合度误差",4.e-6)
    stats = paired_counts(red)
    check(set(stats) == set(m["comparisons"]),split+" 假设族")
    for name,record in stats.items():
        for k,v in record.items():
            close(v, m["comparisons"][name][k],split+" "+name+" "+k)
    return stats


def table(head, rows):
    def row(values):
        return "| " + " | ".join(map(str,values)) + " |"
    return "\n".join([row(head),row(["---"]*len(head))]+[row(v) for v in rows])


def result_cells(record):
    return [f'{record[k]}/50' for k in NAMES]+[f'{record["path_mm"]:.1f}']


def example(ledger):
    """First disagreement by archive order, selected without checking success."""
    outputs = ledger["outputs"]
    for i,root in enumerate(ledger["roots"]):
        for j,t in enumerate(ledger["repeats"]):
            a,b = (outputs[k]["index"][i][j] for k in ("HJ","H0"))
            if a == b:
                continue
            cells = []
            for k,c in (("HJ",a),("H0",b)):
                prob = outputs[k]["probabilities"][i][j][c][0]
                status = "成功" if ledger["labels"][i][j][c][0] else "失败"
                cells.append(f"{k} 选中 {ACTORS[c]}，预测红块成功概率 {prob:.3f}，记录为{status}")
            return (f"按留出账本原顺序，HJ 和 H0 首次选到不同候选的是布局 {root}、低层训练种子 {t}。"
                    + "。".join(cells)+"。")
    return "回顾留出的 50 次选择里，HJ 和 H0 均选中了相同候选。"


def audit86(summary, dev, retrospective):
    """Validate three loaded JSON dictionaries and return Chinese Markdown."""
    try:
        parts = verify_plan(summary)
        stats = {k:verify_part(summary,k,log,parts[k])
                 for k,log in (("dev",dev),("retrospective",retrospective))}
    except (KeyError,TypeError,IndexError,OverflowError) as exc:
        raise ValueError(f"V06 账本缺字段或类型错误，{exc}") from exc

    report = [
        "### 现场来源与可选范围",
        "从 V0.5.5 旧仿真记录中按整批布局重新划分。训练区 30 个根布局共 1,200 条轨迹，"
        "开发和回顾留出各 10 个根布局。每个根布局按低层训练种子形成 5 组，每组有 8 条同起点轨迹。"
        "下表每行使用 50 组共 400 条轨迹。事后上限逐组查看实际结果，红块和整局各自取最好值，两者可能由不同候选实现。",
        table(["分区","红块成功轨迹","全部失败组","有成有败组","全部成功组","红块上限","整局上限"],
              [[title,f'{s["red_candidates"]}/400',f'{50-s["oracle_red"]}/50',
                f'{s["slates_with_variation"]}/50',f'{s["oracle_red"]-s["slates_with_variation"]}/50',
                f'{s["oracle_red"]}/50', f'{s["oracle_whole"]}/50']
               for name,title in PARTS.items() for s in [summary[name]]]),
        "### 已执行候选的结果",
        "每行固定一种旧控制器，分区内各有 50 条实测轨迹。红块成功要求第 290 步前（含）完成一次连续抓起和搬运，"
        "并在第 266–290 步稳定放在色纸上且已脱手。整局沿用 590 步三色放稳、脱手、双腕撤回及跨阶段夹持证据的 "
        "bridge 判据。风险记录红块原诊断窗口内抓空或闭爪滑落的并集，路径取派工后 270 步的右手指尖中心累计位移均值。",
        table(["候选","开发红块","开发整局","开发风险","开发路径 mm","留出红块","留出整局","留出风险","留出路径 mm"],
              [[a]+result_cells(summary["dev"]["archive"][a])+
               result_cells(summary["retrospective"]["archive"][a]) for a in ACTORS]),
        "### 模型从八条候选中选了哪一条",
        "第 20 步后只提供当前红块派工观测及候选首包 5×14 提案。按红块成功分数最高者选一条，同分使用共同随机优先序。"
        "HJ 使用分层预测，H0 去除未来视觉及关系监督，NoAction 去除候选动作后重训，Copy 用当前视觉复制各时距，"
        "Permute 将 HJ 的预测沿候选顺序循环错开一位。中间八列是各候选入选次数，每行合计 50。",
        table(["分区","选法",*ACTORS,"红块","抓空或滑落","路径 mm"],
              [[title,k,*[s["distribution"][a] for a in ACTORS],f'{s["red"]}/50',
                f'{s["empty_or_slip"]}/50',f'{s["path_mm"]:.1f}']
               for part,title in PARTS.items() for k in RANKERS for s in [summary[part]["methods"][k]]]),
        example(retrospective),
        "### 所选轨迹的整局结果",
        "每列从已选的 50 条历史轨迹直接读取整局 bridge 结果。相同首包之后的控制逻辑仍可能不同。"
        "本轮没有新增仿真执行，不能据此分离首包动作的因果效果或推断在线规划成功率。",
        table(["分区",*RANKERS],[[title]+[f'{summary[name]["methods"][k]["whole_bridge"]}/50'
             for k in RANKERS] for name,title in PARTS.items()]),
        "### 红块成功的配对差异",
        "每行均用 HJ 减去对照。新增成功、失败和同分按 50 次选择计。每根布局先对五次重复取均值，"
        "再按 10 个独立根布局重抽样 20,000 次给出 95% 区间。双侧检验枚举 1,024 种根布局差值符号，"
        "各分区内四项比较做 Holm 校正。开发数据只作诊断。未显著不能推断等效。",
        table(["分区","对照","新增成功","新增失败","同分","差值（百分点）","95% 区间（百分点）","双侧 p","Holm p"],
              [[title,k,v["wins"],v["losses"],50-v["wins"]-v["losses"],f'{100*v["delta"]:+.1f}',
                f'[{100*v["ci95"][0]:+.1f}, {100*v["ci95"][1]:+.1f}]',f'{v["p"]:.4f}',f'{v["holm"]:.4f}']
               for part,title in PARTS.items() for k in RANKERS[1:] for v in [stats[part]["HJ-"+k]]]),
        "### 右手子目标误差",
        "每行使用分区内全部 400 条轨迹。各时距单元格依次给出右手指尖中心相对位移的平均欧氏误差（mm）"
        "和绝对闭合度的平均绝对误差（归一化单位）。适配器尚未驱动低层执行，最后一列为 270 步路径预测的平均绝对误差。",
        table(["分区","选法","+5 步","+30 步","+115 步","+270 步","路径误差 mm"],
              [[title,k,*[f"{xyz:.2f} / {jaw:.4f}" for xyz,jaw in
                            zip(s["subgoal_position_mm"],s["subgoal_closure_mae"])],f'{s["path_mae_mm"]:.1f}']
               for name,title in PARTS.items() for k in RANKERS for s in [summary[name]["methods"][k]]]),
        "复算范围限于保存的两份候选账本及汇总。已核对账本摘要、分区、选择顺序、标签计数、代价、误差和配对统计。"
        "三份文件未含完整物理轨迹、首包原始数组及未来视觉特征，无法单凭这些文件重判接触、核验首包完全相同的次数或复算视觉隐状态误差。"
        "回顾留出沿用已运行的布局，仍需在全新布局上接入低层执行后独立确认。"
    ]
    return "\n\n".join(report)+"\n"
