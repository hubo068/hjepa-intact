"""Score closed-loop traces offline. Only signal statistics and final decisions leave A10."""
import sys
import numpy as np
from baseline62 import save,digest
from plan66 import PLAN,read,PROJECT,done,specs
from score65 import score
from sensor65 import measurements, wrist, signal
from pairs65 import analyze

ROOT=PROJECT/"runs"
OUT=ROOT/"v055d_report"
EPS=1.e-6
COLORS=("red","yellow","green")


def packets(x):
    return x.transpose(1,0,2).reshape(10,118,5,14)


def evaluate(job):
    src=ROOT/job["anchor"]
    d=ROOT/job["run"]
    cfg=read(d/"config.json")
    targets=read(d/"targets.json")
    assert abs(cfg["dt"]-1/30)<1.e-7 and cfg["job"]==job
    assert max(read(d/"restore.json").values())<=1.e-4 and done(job)
    assert digest(src/"state.npz")==job["state_sha"]
    assert digest(src/"fork.npz")==job["fork_sha"]
    with np.load(d/"state.npz") as z,np.load(src/"state.npz") as prefix:
        data={k:z[k] for k in z.files}
        for k in ("arm","objects","commands","request"):
            np.testing.assert_array_equal(data[k][:20],prefix[k])
        assert not data["done"].any() and all(np.isfinite(v).all() for v in data.values())
    cmd=packets(data["commands"])
    req=packets(data["request"])[:,4:]
    arm=packets(data["arm"])
    actual,previous=measurements(arm[:,3:-1],cmd[:,3:-1])
    with np.load(d/"deployed.npz") as z:
        assert z["native"].shape[:2]==(570,10) and np.isfinite(z["native"]).all()
        np.testing.assert_array_equal(z["sent"],cmd[:,4:])
        np.testing.assert_array_equal(req,z["decoded"])
        np.testing.assert_allclose(wrist(z["raw"]),req,atol=1.e-7,rtol=0.)
        np.testing.assert_allclose(z["robot"],actual,atol=1.e-6,rtol=0.)
        np.testing.assert_allclose(z["prev"],previous,atol=1.e-6,rtol=0.)
        assert z["views"].shape==(10,114,3,384)
        ids=z["ids"]
        assert all(np.isfinite(z[k]).all() for k in z.files)
        delta=z["raw"]-z["affine"]
        latency=z["latency"]
    for i in range(10):
        for q in range(4,118):
            label=signal(q)[0]
            for a in range(2):
                if label[a] and not targets[i][(label[a]-1)//54]:
                    label[a]=0
            np.testing.assert_array_equal(label,ids[i,q-4])
    altered=np.abs(req-cmd[:,4:])>EPS
    shift=delta.reshape(10,114,5,2,7)
    error=(arm[:,4:]-cmd[:,4:]).reshape(10,114,5,2,7)
    rows=[]
    for i,seed in enumerate(job["seeds"]):
        result=score(data["arm"][:,i],data["objects"][:,i],data["success"][:,i],
                     cfg["objects"],cfg["home"][i],targets[i])
        mask=altered[i]
        rows.append(dict(group=job["policy"],training=job["training"],seed=seed,targets=targets[i],
          edits=int(mask.sum()),edit_steps=int(mask.any(-1).sum()),edit_fifth=int(mask[:,4].sum()),
          edit_axes=mask.sum((0,1)).tolist(),total=int(mask.size),task_edits=0,
          change_mm=float(np.linalg.norm(shift[i,...,:3],axis=-1).mean()*1000),
          change_jaw=float(np.abs(shift[i,...,6]).mean()),
          wrist_gap=float(np.linalg.norm(error[i,...,:3],axis=-1).mean()*1000),**result))
    return dict(rows=rows,job=job["run"],source={k:digest(d/k) for k in
        ("config.json","restore.json","state.npz","deployed.npz","targets.json")},
        latency_ms=(latency*1000).tolist())


def totals(rows):
    return {g:{key:sum(r[key] for r in rows if r["group"]==g)
            for key in ("native","passed","strict","bridge","event","home")}
            for g in sorted(set(r["group"] for r in rows))}


def summary(rows):
    refs={"Affine","Direct","NoGoal"}
    main=analyze([r for r in rows if r["group"] not in refs],read(PLAN)["tests"])
    aux=analyze([r for r in rows if r["training"]==651],
                [("Split","Affine"),("Split","NoGoal"),("Split","Direct")])
    groups={}
    for g in sorted(set(r["group"] for r in rows)):
        rr=[r for r in rows if r["group"]==g]
        per={s:totals([r for r in rr if r["training"]==s])[g]
             for s in sorted(set(r["training"] for r in rr))}
        colors={}
        for c in COLORS:
            pieces=[r["pieces"][c] for r in rr]
            colors[c]={k:sum(int(p[k]) for p in pieces) for k in
              ("target","pickup","transport","bridge","event","passed","dip","slip","separated","empty")}
            colors[c]["end_pickup_mm"]=float(np.median([p["end_pickup_mm"] for p in pieces]))
        groups[g]=dict(n=len(rr),seeds=per,colors=colors,totals=totals(rr)[g],
              min_mm=min(r["min_mm"] for r in rr),near=sum(bool(r["near"]) for r in rr),
              sums={k:sum(r[k] for r in rr) for k in ("edits","edit_steps","edit_fifth","total","task_edits")},
              mean={k:float(np.mean([r[k] for r in rr])) for k in ("wrist_gap","change_mm","change_jaw")})
    return dict(main=main,aux=aux,groups=groups,plan=digest(PLAN))


def run(final):
    OUT.mkdir(exist_ok=True)
    docs=[]
    for job in read(PLAN)["batches"]:
        if not done(job):
            if final:raise ValueError(job["run"])
            continue
        path=OUT/(job["run"]+".json")
        if not path.exists():
            save(path,evaluate(job))
        result=read(path)
        if final:
            assert all(digest(ROOT/job["run"]/k)==h for k,h in result["source"].items())
        docs.append(result)
    rows=[r for d in docs for r in d["rows"]]
    print("scored",len(rows),totals(rows))
    if final:
        assert specs()==read(PLAN) and len(rows)==480
        out=summary(rows)
        out["latency_ms"]=np.quantile([d["latency_ms"] for d in docs],[.5,.95]).tolist()
        save(OUT/"rows.json",rows)
        save(OUT/"summary.json",out)


if __name__=="__main__":
    run(sys.argv[1]=="final")
