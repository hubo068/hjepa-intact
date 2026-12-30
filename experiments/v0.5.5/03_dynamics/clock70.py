"""One-seed paired secondary evaluation. No retraining and no new states."""
import sys
from unittest.mock import patch
import schedule68 as s
from baseline62 import digest,save
from design65 import PROJECT,read

DESIGN=s.LOG/"v055h_timing.json"


def timing():
    return dict(mode=["Observe","Filter"],sources={name:digest(PROJECT/"src"/name)
                for name in ("tempo70.py","clock70.py","launch70.sh","deploy68.py","probe68.py")},
                selection=digest(s.LOG/"v055f_selection.json"),
                baseline="Split 681",layouts=read(s.LOG/"v055f_selection.json")["planned"],
                test="same actor on all 40 layouts with current colour only vs fixed dispatch progress",
                prior=[.10,.80,.10],temperature=2.,primary="descriptive only")


def jobs(stage,rank):
    assert timing()==read(DESIGN) and stage=="timing"
    base=read(s.LOG/"v055g_screen.json")
    j=next(r for r in base["jobs"] if r["key"]=="Split_681" and r["panel"]==f"fresh{rank}")
    assert j["variant"]=="Blend" and j["seeds"]==read(DESIGN)["layouts"][rank]
    return [dict(j,tempo=k,run="v055h_"+k+"_"+j["panel"]) for k in read(DESIGN)["mode"][::1 if rank%2==0 else -1]]


def probe():
    import probe68
    real=probe68.AppLauncher

    class Loader(real):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            import deploy68
            from tempo70 import Progress
            class Reader(deploy68.Tap):
                def __init__(self,j,device):
                    super().__init__(j,device)
                    self.filter=Progress(j["tempo"])

                def __call__(self,**x):
                    # Only colour survives IDs. Skills from the clock are discarded.
                    logits=self.net.stage(x["robot"],x["prev"],x["ids"],x["goals"])
                    ids,skills=self.filter.update(x["ids"],logits)
                    return super().__call__(**dict(x,ids=ids,skills=skills))
            deploy68.Tap=Reader
    with patch.object(probe68,"AppLauncher",Loader),patch.object(s,"panel",jobs):
        probe68.main()


def score():
    from audit66 import evaluate
    from feedback69 import progress
    from evidence66 import OBS
    import numpy as np
    original=read(s.LOG/"v055g_screen.json")
    rows=[]
    checks=[]
    for rank in range(4):
        src=next(r for r in original["jobs"] if r["key"]=="Split_681" and r["panel"]==f"fresh{rank}")
        for j in [src]+jobs("timing",rank):
            with np.load(s.ROOT/src["run"]/"deployed.npz") as first,np.load(s.ROOT/j["run"]/"deployed.npz") as actual:
                for key in OBS:
                    np.testing.assert_allclose(first[key][:,0],actual[key][:,0],rtol=0,atol=1.e-6)
            name=j.get("tempo","Clock")
            checks.append(dict(run=j["run"],mode=name,**progress(j)))
            ev=evaluate(j)["rows"]
            for r in ev:
                rows.append(dict(group=name,seed=r["seed"],bridge=r["bridge"],event=r["event"],
                            passed=r["passed"],native=r["native"],near=bool(r["near"]),
                            pickup=sum(p["pickup"] for p in r["pieces"].values())))
    assert len(rows)==120 and len({(r["seed"],r["group"]) for r in rows})==120
    save(s.ROOT/"v055g_report/timing.json",dict(rows=rows,checks=checks))
    print({k:sum(r["bridge"] for r in rows if r["group"]==k) for k in ("Clock","Observe","Filter")})


if __name__=="__main__":
    if sys.argv[1]=="lock":
        save(DESIGN,timing())
    elif sys.argv[1]=="check":
        assert all(s.finished(j) for j in jobs("timing",int(sys.argv[2])))
    elif sys.argv[1]=="score":
        score()
    else:
        probe()
