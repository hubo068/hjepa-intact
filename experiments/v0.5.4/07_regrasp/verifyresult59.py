"""Independent read-only verification of report59 outputs. Usage: python -B verifyresult59.py DIR"""
import csv, json, random, sys
from pathlib import Path
import numpy as np

SD = [601,602,603]
CELLS = {"Geo":[0], **{g:SD for g in ("End","BC","Head","Full")}}
COL = ("red","yellow","green")
LOST = {"empty","slip"}

def check(actual, **expected):
    for k,v in expected.items():
        if isinstance(v,(float,list,np.ndarray)):
            np.testing.assert_allclose(actual[k],v,atol=1.e-12,rtol=0,err_msg=k)
        elif actual[k]!=v:
            raise ValueError((k,actual[k],v))

def score(v):
    # Convolve the full signed-sum distribution. At most 2**40 assignments.
    pmf=np.ones(1,dtype=np.int64)
    for x in abs(v[v!=0]):
        w=np.zeros(2*x+1,dtype=np.int64)
        w[[0,-1]]=1
        pmf=np.convolve(pmf,w)
    extreme=abs(np.arange(len(pmf))-len(pmf)//2)>=abs(v.sum())
    return dict(wins=int((v>0).sum()),losses=int((v<0).sum()),n=len(v)),float(pmf[extreme].sum()/pmf.sum())

def panel(summary,rows,field):
    ids=sorted({r["seed"] for r in rows})
    n=len(ids)
    data={(r["seed"],r["source"],r["sd"]):int(r[field]) for r in rows}
    assert len(data)==len(rows)==13*n and 0<n<=40
    check(summary,n_layouts=n,field=field)
    check(summary["method"],unit="layout",training_seeds=SD,cells_per_layout=13,bootstrap_draws=20000,bootstrap_seed=590541)
    groups={g:np.array([[data[i,g,k] for k in sds] for i in ids]) for g,sds in CELLS.items()}
    for g,a in groups.items():
        r=summary["groups"][g]
        check(r,runs=a.size,mean_successes=float(a.sum()/a.shape[1]),mean_rate=float(a.mean()))
        for sd,x in zip(CELLS[g],a.T):check(r["by_seed"][str(sd)],successes=x.sum(),n=n,rate=float(x.mean()))
    draws=np.random.default_rng(590541).integers(n,size=(20000,n))
    tests=[]
    for g in ("Geo","End","BC","Head"):
        r=summary["paired"][g]
        change=groups["Full"]-groups[g]
        hits=change.sum(1)
        counts,p=score(hits)
        tests.append((p,g))
        check(r,**counts,ties=int((hits==0).sum()),delta=float(change.mean()),p_exact=p,
              ci95=np.percentile(hits[draws].sum(1)/(3*n),[2.5,97.5]))
        for sd,x in zip(SD,change.T):
            check(r["by_seed"][str(sd)],**score(x)[0],ties=int((x==0).sum()),delta=float(x.mean()))
        for i,z in enumerate(r["layouts"]):
            check(z,seed=ids[i],delta_hits=hits[i],changes=dict(zip(map(str,SD),change[i])))
        assert len(r["layouts"])==n
    order=sorted(tests)
    adjusted=np.minimum(1,np.maximum.accumulate([p*(4-i) for i,(p,g) in enumerate(order)]))
    for (_,g),h in zip(order,adjusted):check(summary["paired"][g],p_holm=float(h))

def parse(x):
    if x in ("True","False",""):return {"True":True,"False":False,"":None}[x]
    return int(x) if x.isdigit() else x

def run(root):
    def table(name):
        with (root/(name+".csv")).open(encoding="utf8",newline="") as f:
            return [{k:parse(v) for k,v in row.items()} for row in csv.DictReader(f)]
    s=json.loads((root/"summary.json").read_text())
    audit=json.loads((root/"audit.json").read_text())
    e,p,o=map(table,("episodes","pieces","observer"))
    assert len(e)==620 and len(p)==len(o)==1860 and len(audit)==62
    eps={(r["run"],r["slot"]):r for r in e}
    assert len(eps)==620 and set(eps)=={(a["run"],i) for a in audit for i in range(10)}
    piece={(r["run"],r["slot"],r["color"]):r for r in p}
    obs={(r["run"],r["slot"],r["color"]):r for r in o}
    assert len(piece)==len(obs)==1860
    for (name,i),r in eps.items():
        b=[piece[name,i,col] for col in COL]
        for c,z in enumerate(b):
            v=obs[name,i,COL[c]]
            for obj in (z,v):check(obj,**{k:r[k] for k in ("seed","split","source","sd","assist","fault")})
            u=v["u"]
            assert 20<=u<=32
            alarm=v["label"] in LOST
            retry=r["recover"] and z["target"] and alarm
            check(v,c=c,target=z["target"],enabled=r["recover"],recover=alarm,eligible=alarm and z["target"],
                  trigger=retry,q=4+28*c+u,step=5*(4+28*c+u),injection=z["injection"])
            assert not z["found"] or retry
            ok=z["lift"] and z["carry"] and z["released"] and z["stable"]
            check(z,recover=r["recover"],attempted=retry,cause=v["label"] if retry else None,at_q=v["q"] if retry else None,
                  passed=ok,first_complete=ok and not retry,retry_success=ok and retry,retry_lift=retry and z["lift"],
                  retry_carry=retry and z["lift"] and z["carry"],action_start=5*v["q"]+21 if retry else 21+140*c)
            if retry and not z["found"]:assert not z["lift"] and not z["carry"]
        count=sum(x["attempted"] for x in b)
        ok=r["home"] and all(x["passed"] for x in b)
        check(r,passed=ok,placement=r["home"] and all(x["stable"] and x["released"] for x in b),
              right=b[0]["passed"] and b[2]["passed"],continuous=ok and all(x["held_continuous"] for x in b),
              fixed60=ok and all(x["held_fixed"] for x in b),attempts=count,retried=bool(count),
              first_only=ok and not count,with_retry=ok and bool(count),separation=bool(r["sep_steps"]))
    for a in audit:
        batch=[eps[a["run"],i] for i in range(10)]
        check(a,slots=10,reprojected_steps=5700,retry_starts=sum(r["attempts"] for r in batch))
        assert all((r["source"],r["sd"])==(a["source"],a["sd"]) for r in batch)
        if batch[0]["split"] in ("fresh","observe"):assert a["plus"] and not a["injected"]
    check(s["audit"],runs=62,steps=5700*62,restore_max=max(a["restore_max"] for a in audit))
    main=[r for r in e if r["split"]=="fresh"]
    shadow=[r for r in e if r["split"]=="observe"]
    dev=[r for r in e if r["split"] in ("pilot","guard","revision")]
    ids=set(random.Random(590817).sample(range(50000000,54000000),40))
    assert (len(main),len(shadow),len(dev))==(520,40,60) and not ids.intersection(r["seed"] for r in dev)
    assert {r["seed"] for r in main}=={r["seed"] for r in shadow}==ids
    assert all(r["assist"]=="steady" and not r["fault"] and r["recover"]==(r["split"]=="fresh") for r in main+shadow)
    assert all((r["source"],r["sd"])==("Full",601) and not r["attempts"] for r in shadow)
    z=[v for v in o if v["split"]=="fresh" and v["target"]]
    valid=[v for v in z if v["truth"]!="unknown"]
    check(s["observer"],n=1560,layouts=40,targets=len(z),adjudicated=len(valid),
          trigger=sum(v["trigger"] for v in z),need=sum(v["truth"] in LOST for v in valid),
          true_trigger=sum(v["truth"] in LOST and v["trigger"] for v in valid),
          false_trigger=sum(v["truth"] not in LOST and v["trigger"] for v in valid),
          missed_trigger=sum(v["truth"] in LOST and not v["trigger"] for v in valid))
    for truth,counts in s["observer"]["confusion"].items():
        check(counts,**{label:sum(v["truth"]==truth and v["label"]==label for v in z) for label in counts})
    def totals(report,rows):
        def sums(a,keys):return {k:sum(r[k] for r in a) for k in keys}
        check(report,n=len(rows),**sums(rows,"native home placement passed continuous fixed60 right first_only retried attempts with_retry separation sep_steps".split()))
        keys=[(r["run"],r["slot"],col) for r in rows for col in COL]
        for col in (*COL,"all"):
            check(report[col],**sums([piece[k] for k in keys if col=="all" or k[2]==col],report[col]))
        for label in ("slip","empty","dip","held","unknown"):
            a=[piece[k] for k in keys if obs[k]["truth"]==label and obs[k]["target"]]
            check(report["outcome_"+label],n=len(a),**sums(a,"attempted found retry_lift retry_carry retry_success passed".split()))
        check(report["observer"],n=len(keys),trigger=sum(obs[k]["trigger"] for k in keys))
    for g in CELLS:totals(s["groups"][g],[r for r in main if r["source"]==g])
    for name in {r["run"] for r in dev}:totals(s["controls"][name],[r for r in dev if r["run"]==name])
    def aligned(name,n):
        a=table(name)
        assert len(a)==40 and {r["seed"] for r in a}==ids
        for r in a:check(r,methods=n,aligned=float(r["t21_mm"])<=1.)
        return {r["seed"] for r in a if r["aligned"]}
    matched=aligned("alignment",13)
    check(s,n_aligned=len(matched))
    panel(s["primary"],main,"passed")
    for field in ("continuous","fixed60","first_only","right","native","placement"):panel(s["secondary"][field],main,field)
    if matched:panel(s["aligned"],[r for r in main if r["seed"] in matched],"passed")
    else:assert s["aligned"] is None
    rec=s["recovery"]
    on=[r for r in main if (r["source"],r["sd"])==("Full",601)]
    totals(rec["enabled"],on)
    totals(rec["shadow"],shadow)
    sub=aligned("recovery_alignment",2)
    check(rec,n_aligned=len(sub))
    for label,use in (("paired",ids),("aligned",sub)):
        if not use:
            assert rec[label] is None
            continue
        for k in ("passed","continuous","fixed60","right","placement","native","separation"):
            a,b=({r["seed"]:int(r[k]) for r in rows} for rows in (on,shadow))
            v=np.array([a[i]-b[i] for i in sorted(use)])
            c,prob=score(v)
            ci=np.percentile(np.random.default_rng(580633).choice(v,(20000,len(v))).mean(1),[2.5,97.5])
            check(rec[label][k],**c,difference=float(v.mean()),p=prob,ci=ci)
    print("Verified 520 main / 40 observe / 60 development, 40 independent layouts, aligned",len(matched),len(sub))

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    run(Path(sys.argv[1]))
