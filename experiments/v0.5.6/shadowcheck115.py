"""Check all time-matched records and freeze the surviving observational claims."""
from pathlib import Path
from math import isfinite
from review114 import result, FIT, RUNS
from science_delivery import digest


def audit_shadow(c,out,plan,files):
    assert plan["budget"]==dict(cpu=5)
    assert c["source"]==digest(RUNS/"research"/FIT/"plan.json")
    assert c["budget_policy"]["withheld"]==[3] and not c["episodes"] and not c["gpu_seconds"]
    for f,v in files.items():
        if f.startswith("src/") and (p:=Path(__file__).with_name(Path(f).name)).exists():
            assert digest(p)==v
    h=result("v056_pair109")
    fitted=result(FIT,"fit")
    old={r["job"]:r for r in h["records"] if r["rows"][0]["group"]=="G6Half"}
    bank={(x["seed"],x["training"]):x for r in old.values() for x in r["rows"]}
    r=out["verify"]
    assert r==out["evaluate"] and r["history"]=="v056_pair109"
    assert out["fit"]==dict(updates=0,episodes=0)
    assert len(old)==len(r["batches"])==4 and set(old)=={a["job"] for a in r["batches"]}
    assert len(bank)==len(r["rows"])==40 and r["packets"]==4560 and r["near_episodes"]==9
    assert set(bank)=={(x["seed"],x["training"]) for x in r["rows"]}
    assert r["groups"]==["G6Half","T12","N12","R12","D12","G6","D0"]
    for b in r["batches"]:
        for path,sha in b["source"].items():
            assert sha==old[b["job"]]["source"][path]==files["runs/"+b["job"]+"/"+path]
        e=b["errors"]
        assert e["raw"]<=1e-4 and e["ref"]<=1e-5 and e["archived_sent"]<=1e-7
    for x in r["rows"]:
        s=x["training"]
        y=bank[x["seed"],s]
        assert x["near"]==y["near"] and x["min_step"]==y["min_step"] and x["crossing"]==y["red"]["crossing"]
        assert abs(x["min_mm"]-y["min_mm"])<.001
        assert set(x["models"])==set(r["groups"])
        for g,m in x["models"].items():
            assert r["weights"][g+"_"+str(s)]==fitted[("G6" if g=="G6Half" else g)+"_"+str(s)]["sha"]
            for mode in ("raw","sent"):
                v=m[mode]
                assert 0<=v["n_near"]<=114 and bool(v["n_near"])==(v["min_mm"]<105.)
                assert v["by_step"]["closest"]["step"]==x["min_step"]
                assert v["by_step"]["closing"]["step"]==x["crossing"]
                assert all(isfinite(p["mm"]) for p in v["by_step"].values())
                if x["near"]:assert v["by_step"]["entry"]["step"]==x["first"]
