"""Rebuild descriptive tables from immutable collection and screen records.

python -B src/review70.py collect .     # project on A10
python -B -m experiments review70.py review results   # downloaded summaries
"""
from pathlib import Path
import json
from math import fsum
import sys

from stats68 import analyze68, GROUPS, TRAINING, METRICS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collection(root):
    cache=root/"cache/v055f"
    out={}
    seen=set()
    for partition,tags in [("training",[f"train{i:02d}" for i in range(7)]),("development",["dev"])]:
        rows=[]
        for tag in tags:
            records=read(cache/f"fix_{tag}.json")["rows"]
            assert len(records)==10
            for r in records:
                assert r["seed"] not in seen
                seen.add(r["seed"])
                v=r["intervention"]
                p=r["result"]["pieces"][r["task"]]
                assert r["usable"]==bool(v["requested"] and v["effective"] and p["target"]
                                          and p["event"] and p["passed"] and not p["slip"])
            rows+=records
        table={}
        for name in sorted({r["case"] for r in rows}):
            a=[r for r in rows if r["case"]==name]
            table[name]=dict(trials=len(a),requested=sum(r["intervention"]["requested"] for r in a),
                             effective=sum(r["intervention"]["requested"] and r["intervention"]["effective"]
                                           for r in a),accepted=sum(r["usable"] for r in a))
        out[partition]=dict(interventions=table,
            examples={k:next((dict(seed=r["seed"],task=r["task"],**r["intervention"]) for r in rows
                              if r["usable"] and r["case"]==k),None) for k in table})
        for prefix,key in (("","original"),("fix_","challenge")):
            files=[read(cache/f"label_{prefix}{tag}.json") for tag in tags]
            assert [i for f in files for i in f["seed"]]==[r["seed"] for r in rows]
            sums={k:[sum(f["counts"][k][i] for f in files) for i in (0,1)]
                  for k in ("valid","hold","risk","lost")}
            frequency=[sum(map(len,ev.values())) for f in files for ev in f["events"]]
            out[partition][key]=dict(events=sum(frequency),affected=sum(i>0 for i in frequency),**sums)
    return out


def contrast(left,right):
    a={r["seed"]:r for r in left}
    b={r["seed"]:r for r in right}
    assert set(a)==set(b) and len(a)==len(left)==len(right)==40
    result={}
    for k in METRICS:
        diff=[int(a[i][k])-int(b[i][k]) for i in a]
        result[k]=dict(won=diff.count(1),lost=diff.count(-1),n=40,
                       left=sum(r[k] for r in left),right=sum(r[k] for r in right))
    return result


def pooled(forecasts,method):
    records=[v for k,v in forecasts.items() if k.startswith(method+"_")]
    assert len(records)==(1 if method=="Clean" else len(TRAINING))
    out={"events":sum(r["events"] for r in records)}
    for horizon in ("5","20"):
        h={}
        for kind in ("normal","swapped","constants"):
            a=[r["forecasts"][kind][horizon] for r in records]
            n=sum(r["count"] for r in a)
            assert n>0
            m=dict(n=n)
            if kind!="constants":
                for k in ("xyz_mm","relative_mm"):
                    m[k]=fsum(r[k]*r["count"] for r in a)/n
            for event in ("hold","lost"):
                b=[r[event] for r in a]
                t={k:sum(r[k] for r in b) for k in ("n","positives","tp","fp","tn","fn")}
                assert t["positives"]==t["tp"]+t["fn"] and t["n"]==sum(t[k] for k in ("tp","fp","tn","fn"))
                t["brier"]=fsum((r["brier"] or 0)*r["n"] for r in b)/t["n"] if t["n"] else None
                m[event]=t
            h[kind]=m
        for k in ("hold","lost"):
            assert len({(v[k]["n"],v[k]["positives"]) for v in h.values()})==1
        out[horizon]=h
    return out


def review(root):
    dest=root/"runs/v055g_report"
    planned=sum(read(root/"logs/v055f_selection.json")["planned"],[])
    rows=read(dest/"rows.json")
    stats=analyze68(rows,planned)
    assert stats==read(dest/"stats.json")
    fit=read(root/"runs/v055g_fit/summary.json")
    assert len(fit)==25
    for i in TRAINING:
        assert len({(fit[f"{g}_{i}"]["init"],fit[f"{g}_{i}"]["draw"]) for g in GROUPS})==1
    split=[r for r in rows if r["training"]==681 and r["group"]=="Split"]
    clean=read(dest/"clean.json")
    assert all(r["group"]=="Clean" and r["training"]==681 for r in clean)
    out=dict(correction=contrast(split,clean),seeds={},by_task={})
    # Descriptive only. This does not enlarge or refit the primary test family.
    import numpy as np
    from pairs65 import RNG_SEED, BOOTSTRAPS, _counts, _summary
    index={(r["seed"],r["training"],r["group"]):int(r["bridge"]) for r in rows}
    delta=np.asarray([[index[s,t,"Blind"]-index[s,t,"Inv"] for t in TRAINING] for s in stats["seeds"]])
    boot=np.random.default_rng(RNG_SEED).integers(len(planned),size=(BOOTSTRAPS,len(planned)))
    out["latent"]=dict(_summary(delta.mean(1),stats["seeds"],boot),votes=_counts(delta))
    for g in GROUPS:
        out["seeds"][g]=[stats["by_training"][str(t)]["counts"][g]["bridge"] for t in TRAINING]
        block={}
        for color in ("red","yellow","green"):
            samples=[r["pieces"][color] for r in rows if r["group"]==g]
            block[color]={k:sum(int(e[k]) for e in samples) for k in
                          ("target","pickup","steady","passed","slip","dip","empty")}
        out["by_task"][g]=block
    if (dest/"timing.json").exists():
        times=read(dest/"timing.json")
        out["progress"]={}
        for name in ("Clock","Observe","Filter"):
            subset=[r for r in times["rows"] if r["group"]==name]
            checks=[v for v in times["checks"] if v["mode"]==name]
            assert len(checks)==4
            pair=contrast(subset,split)
            if name=="Clock":
                assert all(a["won"]==a["lost"]==0 for a in pair.values())
            out["progress"][name]=dict(pair=pair,pickup=sum(r["pickup"] for r in subset),
                 near=sum(r["near"] for r in subset),
                 **{k:sum(v[k] for v in checks) for k in ("active","correct","steps","stalled","reverse","skipped")})
    if (dest/"forecasts.json").exists():
        forecasts=read(dest/"forecasts.json")
        out["prediction"]={g:pooled(forecasts,g) for g in ("Split","Fwd","Clean")}
    return out


def examples(root):
    """Post hoc diagnostic examples only. No layout selection in the controller."""
    import numpy as np
    from auditbase62 import PAPERS,COLORS
    from motion64 import xyz,_tcp
    from baseline62 import digest
    report=root/"runs/v055g_report"
    plan=read(root/"logs/v055g_screen.json")
    raw=read(report/"rows.json")
    conditions=[("Split",682,84434808,"green"),("Split",681,82905692,"red"),
                ("BC",681,84992563,"yellow"),("Split",681,84992563,"yellow"),
                ("Split",682,85445695,"red")]
    data=[]
    for group,k,seed,col in conditions:
        job=next(j for j in plan["jobs"] if j["key"]==f"{group}_{k}" and seed in j["seeds"])
        i=job["seeds"].index(seed)
        folder=root/"runs"/job["run"]
        names=read(folder/"config.json")["objects"]
        row=next(v for v in raw if (v["group"],v["training"],v["seed"])==(group,k,seed))
        piece=row["pieces"][col]
        path=folder/"state.npz"
        assert digest(path)==read(report/(job["run"]+".json"))["source"]["state.npz"]
        with np.load(path) as z:
            obj,cmd=z["objects"][:,i],z["commands"][:,i]
        c=COLORS.index(col)
        a=int(c!=1)*7
        t=20+140*c+54
        block=obj[:,names.index(col+"_brick")]
        center=xyz(block,.020)
        paper=obj[:,names.index(PAPERS[c]+"_paper"),:3]
        def err(v):
            return float(np.linalg.norm(v[:2]-center[t-55,:2])*1000)
        data.append(dict(group=group,training=k,seed=seed,color=col,bridge=row["bridge"],
                    status=piece["status"],goal=piece["goal_mm"],measured=piece["measured_mm"],
                    block_shift=err(center[t]),command=err(_tcp(cmd[:,a:a+7])[t]),
                    first_slip=piece["first_slip"],delta_end=((block[-1,:3]-paper[-1])*1000).tolist()))
    return data


def render(rows,directory):
    # The frozen renderer prints one decimal. Keep exact decimal ratios up to
    # that rounding step, e.g. 102/160 = 63.75%, displayed as 63.8%.
    from decimal import Decimal
    from stats68 import render68
    summary=analyze68(rows)
    for g in GROUPS:
        summary["groups"][g]["bridge"]=Decimal(summary["counts"][g]["bridge"])/summary["pairs"]
    render68(summary,directory)


if __name__=="__main__":
    if sys.argv[1]=="figures":
        render(read(Path(sys.argv[2])),Path(sys.argv[3]))
    else:
        op={"collect":collection,"review":review,"examples":examples}[sys.argv[1]]
        print(json.dumps(op(Path(sys.argv[2])),allow_nan=False,indent=2))
