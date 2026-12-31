"""Same-input, one-packet counterfactuals. Never feed a shadow action back."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from statistics import median

import numpy as np


ACTORS = ("Full", "C101")
RUNS = {3072: "v056_dev98", 3073: "v056_fork100"}
CUTS = {21: "red", 26: "red", 40: "yellow", 44: "yellow", 68: "green", 72: "green"}
INPUT = ("views", "robot", "prev", "ids", "skills", "goals")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _verified(run, stage, sources):
    d = Path("runs/research") / run
    st = json.loads((d/"state.json").read_bytes())
    h = _digest((d/"plan.json").read_bytes())
    assert st["status"] == "done" and h == st["plan_sha256"]
    a = st["accepted"][stage]
    raw = (d/a["path"]/"out/result.json").read_bytes()
    assert _digest(raw) == a["hashes"]["result.json"]
    result = json.loads(raw)
    assert result["stage"] == stage and result["plan"] == h
    sources[run] = dict(plan=h, stage=stage, result=_digest(raw))
    return result["result"]


def _input(z, i, torch):
    # Exactly one observation. A distinct copy per actor rules out mutation.
    return {k: torch.tensor(z[k][:, i], dtype=torch.long if k in ("ids", "skills")
                            else torch.float32) for k in INPUT}


def _mm(x):
    return float(1000*np.linalg.norm(x))


def _values(center, measured, last, ref, raw, cmd, arm):
    out = {}
    for a,side in enumerate(("left","right")):
        s = slice(7*a, 7*a+7)
        current = measured[s]
        p = cmd[:,s]
        detail = dict(input_xy=_mm(current[:2]-center[:2]), input_dz=float(1000*(current[2]-center[2])),
                      input_jaw=float(current[6]), ref_xy=_mm(ref[-1,s][:2]-center[:2]),
                      raw_xy=_mm(raw[-1,s][:2]-center[:2]), xy=_mm(p[-1,:2]-center[:2]),
                      dz=float(1000*(p[-1,2]-center[2])), jaw=float(p[-1,6]),
                      projection=_mm(p[-1,:3]-raw[-1,s][:3]),
                      jump=_mm(p[0,:3]-last[s][:3]), jaw_jump=float(p[0,6]-last[s][6]))
        out[side] = detail
        if arm == a:
            out.update(detail)
    return out


def _difference(a, b, arm):
    raw, ref, sent = a
    raw2, ref2, sent2 = b
    out = {}
    for i,side in enumerate(("left","right")):
        s = slice(7*i, 7*i+3)
        diff = sent[:,s]-sent2[:,s]
        detail = dict(ref_gap=_mm(ref[-1,s]-ref2[-1,s]), raw_gap=_mm(raw[-1,s]-raw2[-1,s]),
                      sent_gap=_mm(diff[-1]), packet_gap=float(np.linalg.norm(diff,axis=1).mean()*1000),
                      jaw_gap=float(abs(sent[-1,7*i+6]-sent2[-1,7*i+6])))
        out[side] = detail
        if i == arm:
            out.update(detail)
    return out


def _one(record, history, seed, actors):
    import torch
    from sensor65 import tcp, wrist
    from measure57 import xyz
    from pick51 import project
    from actor97 import step
    name = record["job"]
    def data(k):
        b = (Path("runs")/name/k).read_bytes()
        assert _digest(b) == record["source"][k]
        return b
    cfg = json.loads(data("config.json"))
    j = cfg["job"]
    assert j["run"] == name and j["policy"] == history and j["training"] == seed
    assert "switch_q" not in j and j["use"] == "one" and not j["recovery"]
    roots = j["seeds"]
    assert len(set(roots)) == len(roots) == 10 and [r["seed"] for r in record["rows"]] == roots
    with np.load(BytesIO(data("state.npz")), allow_pickle=False) as st:
        measured, commands, objects = [st[k] for k in ("arm","commands","objects")]
    with np.load(BytesIO(data("deployed.npz")), allow_pickle=False) as z:
        obs = {k:z[k] for k in INPUT}
        raw, base, sent = z["raw"],z["affine"],z["sent"]
    assert raw.shape == sent.shape == base.shape == (10,114,5,14)
    np.testing.assert_array_equal(commands[20:].reshape(114,5,10,14).transpose(2,0,1,3),sent)
    errors = dict(raw=0.,ref=0.,projected=0.,shared_ref=0.)
    rows, samples = [], {}
    with torch.inference_mode():
        for i in range(114):
            q = i+4
            t = q*5-1
            first = {}
            for g in ACTORS:
                y, r, _, _, _ = step(actors[g], _input(obs, i, torch), None, "one")
                y, r = y.numpy(),r.numpy()
                assert y.shape == r.shape == (10,5,14) and np.isfinite(y).all()
                # Project from the last *observed* request under either actor.
                p = np.stack([project(last, pred)[0] for last,pred in zip(commands[t], wrist(y))])
                if g == history:
                    for k,a,b,tol in (("raw",y,raw[:,i],1.e-4),("ref",r,base[:,i],1.e-5)):
                        np.testing.assert_allclose(a,b,atol=tol,rtol=tol,equal_nan=False)
                        errors[k] = max(errors[k],float(np.abs(a-b).max()))
                    errors["projected"] = max(errors["projected"],float(np.abs(p-sent[:,i]).max()))
                first[g] = (y,r,tcp(p.reshape(-1,7)).reshape(10,5,14))
            gap = float(np.abs(first["Full"][1]-first["C101"][1]).max())
            assert gap <= 1.e-6
            errors["shared_ref"] = max(errors["shared_ref"],gap)
            if q not in CUTS:
                continue
            # Scoring-only, after both policies have returned. Use the object
            # at the packet boundary, never its later, action-dependent pose.
            color = CUTS[q]
            arm = int(color != "yellow")
            center = xyz(objects[t,:,cfg["objects"].index(color+"_brick")], .020)
            hand = tcp(measured[t].reshape(-1,7)).reshape(10,14)
            last = tcp(commands[t].reshape(-1,7)).reshape(10,14)
            for l,root in enumerate(roots):
                for g in ACTORS:
                    block = tuple(a[l].copy() for a in first[g])
                    samples[root,q,g] = block
                    rows.append(dict(job=name, training=seed, seed=root, q=q, color=color, actor=g,
                                     history=history, target=bool(obs["ids"][l,i,arm]),
                                     **_values(center[l],hand[l],last[l],*block,arm)))
    return dict(job=name, seed=seed, history=history, packets=1140, errors=errors,
                source={k:record["source"][k] for k in ("config.json","state.npz","deployed.npz")},
                weight=j["weights"]), rows, samples


def collect():
    import torch
    from live98 import load_actor
    torch.set_num_threads(2)
    sources, batches, rows = {}, [], []
    fit = _verified("v056_fit97","fit",sources)
    for seed,run in RUNS.items():
        records = _verified(run,"verify",sources)["records"]
        actors, samples = {}, {}
        for g in ACTORS:
            k = f"{g}_{seed}"
            actors[g] = load_actor(dict(policy=g,training=seed,dir="v056_fit97",key=k,
                                         weights=fit[k]["sha"],use="one"))
        for h in ACTORS:
            record, = [b for b in records if b["job"] == f"{run}_{h}_{seed}_0"]
            batch, subset, samples[h] = _one(record,h,seed,actors)
            assert batch["weight"] == fit[f"{h}_{seed}"]["sha"]
            batches.append(batch)
            rows.extend(subset)
        assert samples["Full"].keys() == samples["C101"].keys()
        for row in rows:
            if row["training"] != seed:
                continue
            h,g,q,root = (row[k] for k in ("history","actor","q","seed"))
            arm = int(CUTS[q] != "yellow")
            row["change_actor"] = _difference(samples[h][root,q,"C101"],samples[h][root,q,"Full"],arm)
            row["change_history"] = _difference(samples["C101"][root,q,g],samples["Full"][root,q,g],arm)
    tables,captions = summarize(rows)
    return dict(sources=sources,batches=batches,rows=rows,tables=tables,captions=captions)


def summarize(rows):
    groups = {}
    for r in rows:
        k = (r["q"], r["history"], r["actor"])
        cells = groups.setdefault(k,{})
        key = (r["training"],r["seed"])
        assert key not in cells
        cells[key] = r
    assert len(rows) == 480 and len(groups) == 24
    cells = set(next(iter(groups.values())))
    assert len(cells) == 20 and all(set(v) == cells for v in groups.values())
    assert {s for s,_ in cells} == set(RUNS) and len({l for _,l in cells}) == 10
    def med(v,k):
        return f'{median(x[k] for x in v):.2f}'
    def table(head, lines):
        return "\n".join("| "+" | ".join(map(str,row))+" |" for row in [head,["---"]*len(head),*lines])
    a,b = [],[]
    for q in CUTS:
        for h in ACTORS:
            f,c = [list(groups[q,h,g].values()) for g in ACTORS]
            assert all(x["target"] == y["target"] for x,y in zip(f,c))
            dif = [x["change_actor"] for x in f]
            a.append([q,h,sum(x["target"] for x in f),med(f,"input_xy"),med(f,"ref_xy"),
                      *(med(f,k)+" / "+med(c,k) for k in ("xy","dz","jaw","jump")),
                      med(dif,"packet_gap"),med(dif,"sent_gap")])
        for g in ACTORS:
            f,c = [list(groups[q,h,g].values()) for h in ACTORS]
            dif = [x["change_history"] for x in f]
            b.append([q,g,*(med(dif,k) for k in ("ref_gap","raw_gap","packet_gap","sent_gap","jaw_gap")),
                      *(med(f,k)+" / "+med(c,k) for k in ("xy","dz","jaw"))])
    headers = [["包","历史","定位","输入水平","参考水平","水平 F / C","高差 F / C","闭合 F / C",
                "首步变化 F / C","五步差","末点差"],
               ["包","动作头","参考差","合成差","五步差","末点差","闭合差","水平 F / C","高差 F / C","闭合 F / C"]]
    captions = [
        "同一真实观测和上包实发历史，分别计算 Full（F）和 C101（C）的一包指令。每行 10 个布局 × 2 个种子。"
        "定位为有效目标次数，缺失也保留。红块看 21、26 包，黄块看 40、44 包，绿块看 68、72 包。"
        "水平和有符号高差相对于发包前物体中心，闭合越大表示夹得越紧。首步变化指相对上包实发末点的三维距离。"
        "五步差为两个投影后动作包逐步三维距离的均值，末点差只看第五步。均报告执行臂中位数，距离为毫米。",
        "固定动作头，改用 Full 或 C101 实际访问的历史。每行 20 对，F / C 顺序在此表示历史来源。"
        "参考差和合成差取投影前末点，五步差、末点差及闭合绝对差取投影后。"
        "不同历史同时改变了物体、两臂状态和视觉目标。此处检验输出敏感性，未执行替代动作，不能据此推断抓取成功率。"]
    return [table(head,lines) for head,lines in zip(headers,(a,b))],captions
