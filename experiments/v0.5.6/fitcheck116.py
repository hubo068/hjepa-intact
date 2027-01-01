"""Audit the 24 new fits and the unmodified four historical controls using signed receipts."""
import math
from stats118 import MAIN, SEEDS, REFERENCE
from review118 import result, FIT

OLD="v056_fit112"


def audit_fit(out,c,plan,files):
    trained=out["fit"]
    v=out["verify"]
    pilot=out["pilot"]
    old=result(OLD,"fit")
    assert out["unit"]==dict(tests=True) and out["evaluate"]==v
    assert pilot["meta"]==result("v056_fit92","pilot")["meta"]
    assert len(pilot["meta"]["train_seeds"])==34
    assert c["grid"]==REFERENCE and c["seeds"]==list(SEEDS)
    assert (c["steps"],c["batch"],c["dyn_steps"],c["dyn_batch"])==(1200,256,600,16)
    assert plan["budget"]["updates"]==22800
    assert set(c["training"])=={f"{g}_{s}" for g in MAIN[4:] for s in SEEDS}
    assert set(trained)==set(v)=={f"{g}_{s}" for g in MAIN for s in SEEDS}
    assert len({rec["sha"] for rec in trained.values()})==32
    assert set(pilot["probes"])==set(MAIN[4:])
    assert set(pilot["stats"])=={"0.0","0.0625","0.125","0.25"}
    for k in ("mean","std"):
        assert pilot["meta"]["stats"][k]==pilot["stats"]["0.25"][k]
        assert len({tuple(a[k]) for a in pilot["stats"].values()})==4
    for g,p in pilot["probes"].items():
        assert p["init"]==trained[g+"_3072"]["init"]
        if g in MAIN[4:11]:
            assert p["grad"]>0
            if g!="Clock":assert p["initial"]<1.e-6
        else:
            forward=g in ("I10","I11")
            inverse=g in ("I01","I11")
            assert (p["gradients"]["forward"]>0)==forward
            assert ("local" in p["branches"])==inverse
            assert ("forward" in p["branches"])==forward
            assert ("adapter" in p["terms"])==(g!="BC")
            if inverse:
                r=p["inverse"]
                assert r["visual"] and r["views_l1"]>0
                assert all(r[k]==0 for k in ("measured_l1","tracking_l1","prev_l1","perturb_loss"))
    for s in SEEDS:
        def row(g):return trained[f"{g}_{s}"]
        for g in MAIN[:4]:
            assert row(g)==old[f"{g}_{s}"]
        for k in ("draw","init","fixed","learned"):
            assert len({row(g)[k] for g in MAIN[3:10]})==1
        for k in ("draw","init","actor"):
            assert len({row(g)[k] for g in MAIN[11:]})==1
        assert row("Clock")["zero_sha"]==row("Zero")["sha"]
        assert row("I11")["draw"]==row("C101")["draw"]
        for g in MAIN[4:]:
            r=row(g)
            assert r["source"]==FIT and (r["name"],r["seed"],r["alpha"])==(g,s,REFERENCE[g])
            assert r["gpu"] in (0,1,2) and r["init"]!=r["after"] and r["seconds"]>0
            dyn=g in MAIN[11:]
            assert [j["step"] for j in r["logs"]]==([1,300,600] if dyn else [1,600,1200])
            for j in r["logs"]:
                assert j["grad"]>0 and math.isfinite(j["loss"])
                if dyn:
                    assert set(j["terms"])==set(pilot["probes"][g]["terms"])
                    assert j["gradients"]["actor"]>0 and r["actor"]!=r["actor_after"]
                    assert (j["gradients"]["forward"]>0)==(g in ("I10","I11"))
                elif g!="Clock":
                    assert r["base_sha"]==row("C101")["sha"] and r["prior_sha"]==row("G6")["sha"]
                    assert (j["terms"]["propagate"]>0)==(g in ("Robust","Small","Zero"))
                    assert (j["terms"]["robust"]>0)==(g!="Clean")
    for k,r in v.items():
        assert len(r["by_root"])==10 and abs(r["mm"]-sum(r["by_root"])/10)<1e-4
        assert r["n_close"]>0 and r["n_hold"]>0
        assert all(math.isfinite(r[t]) and r[t]>=0 for t in ("mm","last","jaw","close_z_mm","hold_mm"))
        if k in old:assert abs(r["mm"]-result(OLD)[k]["pred"]["mm"])<1.e-4
