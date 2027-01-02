"""Common R12 prefix in development. No prefix override in independent evaluation."""
import sys,random
from baseline62 import save
from schedule68 import sort,finished
from protocol100 import inputs
from protocol121 import (active, ROOT,ROOTS,DEV,PAIR,HDEV,HPAIR,HIGH,FIT,LAST,OLD,G6,BASE,DEV_ANCHOR,
                         DG,PG,HG,LOW,LOWTEST,HIGHTEST,SEEDS,artifact,load,digest,receipts,
                         contract,config,run_many,bounded,COUNT)
from roots123 import scoped,a,devices
import runtime123


def design():
    run=active()
    assert run in (DEV,PAIR,HDEV,HPAIR)
    cfg=config()
    high=run in (HDEV,HPAIR)
    dev=run in (DEV,HDEV)
    groups=HG if high else DG if dev else PG
    tests=() if dev else HIGHTEST if high else LOWTEST
    training=SEEDS[:1] if dev else SEEDS
    roots=cfg["dev" if dev else "layouts"]
    files=["src/"+s for s in ("launch123.sh","probe123.py","live123.py","test_live123.py","runtime123.py",
        "stats124.py","test_stats124.py","trace87.py","scene121.py","vision100.py","test_vision100.py","dyn122.py")]
    if dev:
        prefix=artifact("v056_anchor89","verify")["prefix"][DEV_ANCHOR]
        assert all(digest(ROOT/"runs"/DEV_ANCHOR/k)==v for k,v in prefix.items())
        anchors=[DEV_ANCHOR]
    else:
        with scoped(roots):
            assert artifact(ROOTS,"verify")==dict(prefix=a.inspect(),roots=roots)
            anchors=[j["run"] for j in a.batches()]
        files+=receipts(ROOTS,"verify")+receipts(HDEV if high else DEV,"verify")
    if high:
        files+=receipts(HIGH,"fit","verify")+["src/plan127.py"]
    files+=inputs(anchors)+[runtime123.DEV]+receipts(FIT,"fit","verify")+receipts(LAST,"fit","verify")
    weights={**artifact(LAST,"fit"),**artifact(FIT,"fit")}
    def ck(g,s):
        k=f"{g}_{s}"
        r=weights[k]
        assert r["source"]==(FIT if g in LOW else OLD if g=="R12" else LAST)
        path="weights/"+r["source"]+"/"+k+".pt"
        assert digest(ROOT/path)==r["sha"]
        files.append(path)
        return dict(policy=g,training=s,weights=r["sha"],key=k,dir=r["source"])
    jobs=[]
    for panel,anchor in enumerate(anchors):
        for s in training:
            for g in groups:
                low=({"A":"BC","B":"BC","C":"I11","D":"I11"}[g] if high else "R12" if g=="Repeat" else g)
                record=ck(low,s)
                name=f"{run}_{g}_{s}_{panel}"
                j=sort(anchor,name,g,s,record["weights"],record["key"],record["dir"],str(panel))
                assert j["seeds"]==roots[10*panel:10*panel+10]
                j.update(low=low,prefix=ck("R12",s) if run==DEV else None,use="one",fallback=True)
                if high:
                    f=f"weights/{HIGH}/plan_{s}.pt"
                    files.append(f)
                    sha=digest(ROOT/f)
                    assert sha==artifact(HIGH,"fit")[str(SEEDS.index(s))]["sha"]
                    j.update(planner=f,planner_sha=sha,mode127="H0" if g in ("A","C") else "HJ")
                jobs.append(j)
    if not high:
        for s in training:
            files.extend((f"weights/{BASE}/C101_{s}.pt",f"weights/{G6}/G6_{s}.pt"))
    assert len(jobs)*10==COUNT[run]
    shuffle=5612402+(DEV,PAIR,HDEV,HPAIR).index(run)
    random.Random(shuffle).shuffle(jobs)
    return contract(run,files,dict(unit={},pilot={},fit={},evaluate=dict(episodes=COUNT[run],gpu_seconds=cfg["allocation"][run]),verify={}),
        "A-D candidate-conditioned goal control" if high else "Matched spatial actor factorial and yellow transfer",
        hypothesis="Predictive goals can help or harm motor execution." if high else "Forward and visual inverse may improve or impair full sorting.",
        criterion=cfg["criterion"] if not dev else "All developer cases, descriptive only. Common R12 through step 160 only for low pilot. Require simultaneous prefix agreement within 1e-6 to report matched observed histories. Never assert internal simulator equivalence.",
        groups=list(groups),training=list(training),tests=list(tests),primary="event",shuffle=shuffle,
        layouts=roots,jobs=jobs,reference={g:.125 for g in groups},device_schedule=devices(run),
        control="Fixed assignment, 590 steps, no recovery, full packets except explicitly shared developer prefix, critical truth scoring only.")

def execute(stage,plan):
    run=active()
    cfg=plan["campaign"]
    jobs=cfg["jobs"]
    out=ROOT/"runs"/run
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_live123","test_stats124","test_audit93","test_vision100"]],False)
        return dict(tests=True)
    if stage=="pilot":
        return dict(smoke=runtime123.verify([j for j in jobs if j["panel"]=="0"]))
    if stage=="fit":
        return dict(updates=0,weights={j["run"]:j["weights"] for j in jobs})
    if stage=="evaluate":
        out.mkdir()
        save(out/"schedule.json",jobs)
        bounded([["bash","src/launch123.sh",str(i),run] for i in range(3)])
        assert all(finished(j) for j in jobs)
        return dict(episodes=len(jobs)*10,schedule=digest(out/"schedule.json"))
    assert stage=="verify" and load(out/"schedule.json")==jobs
    from live123 import replay
    from stats124 import analyze
    v=replay(jobs)
    for b,j in zip(v["records"],jobs,strict=True):
        assert b["job"]==j["run"] and [r["seed"] for r in b["rows"]]==j["seeds"]
        assert b["selected"]==[1140,0] and max(b["first"].values())<1.e-6
        assert all(r["total"]==7980 and r["task_edits"]==0 for r in b["rows"])
        assert b["reference_coefficient"]==.125
    v["statistics"]=analyze(v["records"],cfg["layouts"],cfg["groups"],cfg["training"],cfg["tests"])
    return v
