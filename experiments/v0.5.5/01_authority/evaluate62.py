"""Rebuild scores from saved 5x14 arrays. The sampling unit is a trajectory."""
import json
from pathlib import Path
import numpy as np
import metrics62 as M
import triplet62 as T
import windows62 as W
from fit62 import JOBS,SHARED,SEEDS,DEST,WEIGHTS

FIELDS=("xyz_mm","end_mm","angle_deg","jaw","moving_mm","idle_mm","jaw_change")
CONTRASTS=[("I11","I00"),("I11","I01"),("I11","I10"),("I00","bc"),("I11","bc")]


def check():
    data={}
    for group,s in JOBS:
        path=DEST/f"{group}_{s}"
        r=T.read(path/"result.json")
        rep,task=r["rep"],r["task"]
        if (rep,task) not in data:data[rep,task]=W.load("val",task,rep)
        d,norm=data[rep,task]
        assert r["group"]==group and r["seed"]==s
        assert r["cache"]==T.sha(T.CACHE/"complete.json")
        assert r["weights"]==T.sha(WEIGHTS/(path.name+".pt"))
        assert T.sha(path/"prediction.npz")==r["pred"]
        with np.load(path/"prediction.npz") as f:
            for k in ("task","ep","t"):np.testing.assert_array_equal(d[k],f[k])
            assert M.scores(d,norm,f["pred"])==r["rows"]
        assert M.scores(d,norm,M.hold(d,norm))==r["hold"]
        yield group,s,r


def template():
    train,_=W.load("dev")
    val,norm=W.load("val")
    mean=np.stack([train["action"][train["task"]==t].mean(0) for t in range(3)])
    rows=M.scores(val,norm,mean[val["task"]])
    return {(r["task"],r["ep"]):r for r in rows}


def panel(records):
    root={}
    for group,s,r in records:
        rows=root.setdefault(group,{}).setdefault(s,{})
        for item in r["rows"]:
            k=(item["task"],item["ep"])
            assert k not in rows
            rows[k]=item
        if group=="I11":
            root.setdefault("hold",{0:{}})[0]={(v["task"],v["ep"]):v for v in r["hold"]}
    root["template"]={0:template()}
    keys=sorted(root["hold"][0])
    assert len(keys)==36 and all(sum(k[0]==t for k in keys)==12 for t in range(3))
    a={}
    for g,per in root.items():
        if g.startswith("single"):continue
        combos=per if g!="hold" else {0:per[0]}
        assert all(sorted(v)==keys for v in combos.values())
        a[g]=np.asarray([[[rows[k][f] for f in FIELDS] for k in keys] for rows in combos.values()],float)
    a["MT1"]=np.asarray([[[root["single"+str(k[0])][SEEDS[0]][k][f] for f in FIELDS] for k in keys]],float)
    return keys,a


def pair(delta):
    d=delta.reshape(3,12)
    rng=np.random.default_rng(620611)
    idx=rng.integers(12,size=(20000,3,12))
    boot=d[np.arange(3)[None,:,None],idx].mean((1,2))
    signs=rng.choice([-1,1],size=(100000,36))
    p=float((1+(np.abs((signs*delta).sum(1))>=abs(delta.sum())-1.e-10).sum())/100001)
    return dict(delta_mm=float(delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist(),
                improved=int((delta<0).sum()),worse=int((delta>0).sum()),ties=int((delta==0).sum()),
                p=p,by_task=d.mean(1).tolist())


def analyze(rows):
    assert len(rows)==len(JOBS) and set((g,s) for g,s,_ in rows)==set(JOBS)
    for seed in SEEDS:
        core=[r for g,s,r in rows if s==seed and g in SHARED]
        assert len({r["draws"] for r in core})==1
        obj=[r for r in core if r["group"]!="bc"]
        assert len({r["pre_actor"] for r in obj})==1 and len({r["init"] for r in obj})==1
        assert all((r["fw"],r["inv"])==(g[1]=="1",g[2]=="1") for r in obj for g in [r["group"]])
    keys,a=panel(rows)
    def summary(x):
        out=[]
        for t in range(3):
            z=x[:,12*t:12*(t+1)]
            out.append({k:float(np.nanmean(z[:,:,i])) if np.isfinite(z[:,:,i]).any() else None
                        for i,k in enumerate(FIELDS)})
        return out
    groups={g:summary(v) for g,v in a.items()}
    seeds={g:[summary(x[None]) for x in a[g]] for g in SHARED}
    xy={g:v[:,:,0].mean(0) for g,v in a.items()}
    tests={g+"-"+ref:pair(xy[g]-xy[ref]) for g,ref in CONTRASTS}
    prev=0.
    for j,v in enumerate(sorted(tests.values(),key=lambda z:z['p'])):
        prev=max(prev,min(1.,(len(tests)-j)*v["p"]))
        v["holm"]=prev
    inter=xy["I11"]-xy["I10"]-xy["I01"]+xy["I00"]
    n={}
    first=next(r for g,s,r in rows if g=="I11" and s==SEEDS[0])
    for t in range(3):
        items=[i for i in first["rows"] if i["task"]==t]
        n[t]={k:sum(i[k] for i in items) for k in ("n","moving_n","idle_n","jaw_change_n")}
    return dict(n=n,groups=groups,seeds=seeds,tests=tests,interaction_mm=float(inter.mean()),
                interaction_task=inter.reshape(3,12).mean(1).tolist(),keys=keys,
                train_proxy=first["counts"],sampled=first["sampled"])


if __name__=="__main__":
    result=analyze(list(check()))
    print(result["tests"])
    with (DEST/"summary.json").open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
