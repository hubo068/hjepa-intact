"""Independently validate training, scale reuse and offline paired diagnostics."""
import math
from stats114 import DEVGROUPS as DG, SEEDS, REFERENCE
from review114 import result, FIT

OLD="v056_fit107"
BASE="v056_fit97"


def audit_fit(out,c,plan,files):
    trained=out["fit"]
    v=out["verify"]
    pilot=out["pilot"]
    original=result(OLD,"fit")
    baseline=result(OLD)
    assert out["unit"]==dict(tests=True)
    assert out["evaluate"]==v
    assert pilot["meta"]==result("v056_fit92","pilot")["meta"]
    assert len(pilot["meta"]["train_seeds"])==34
    assert c["grid"]==REFERENCE and c["seeds"]==list(SEEDS)
    assert c["steps"]==1200 and c["batch"]==256 and plan["budget"]["updates"]==19200
    assert set(c["training"])=={f"{g}_{s}" for g in DG[4:] for s in SEEDS}
    assert len(trained)==len({rec["sha"] for rec in trained.values()})==20
    assert len(v)==24
    assert set(pilot["probes"])==set(DG[4:])
    assert set(pilot["stats"])=={"0.0","0.125","0.25"}
    old=pilot["meta"]["stats"]
    for k in ("mean","std"):
        assert old[k]==pilot["stats"]["0.25"][k]
        assert len({tuple(a[k]) for a in pilot["stats"].values()})==3
    for g,t in pilot["probes"].items():
        assert t["grad"]>0 and 0<=t["initial"]<1e-6 and (t["safety"]>0)==g.startswith("D")
        assert t["init"]==trained[g+"_3072"]["init"]
    for s in SEEDS:
        for n,d in (("G6",OLD),("C101",BASE)):
            t=f"{n}_{s}"
            assert trained[t]==dict(original[t],source=d)
            assert files[f"weights/{d}/{t}.pt"]==trained[t]["sha"]
        for k in ("init","fixed","draw","learned"):
            assert len({trained[f"{n}_{s}"][k] for n in DG[4:]})==1
        for g in DG:
            k=f"{g}_{s}"
            row=v[k]
            if g in DG[4:]:
                item=trained[k]
                assert item["name"]==g and item["seed"]==s and item["alpha"]==REFERENCE[g]
                assert item["source"]==FIT and item["gpu"]==c["training"].index(k)%3
                assert item["init"]!=item["after"] and item["learned"]>0
                assert item["base_sha"]==original[f"C101_{s}"]["sha"]
                assert item["prior_sha"]==original[f"G6_{s}"]["sha"]
                assert [l["step"] for l in item["logs"]]==[1,600,1200]
                for log in item["logs"]:
                    assert log["grad"]>0 and all(math.isfinite(t) for t in log.values())
                    cost=log["fit"]+.15*log["robust"]+(.15*log["margin"] if g.startswith("D") else 0.)
                    assert abs(cost-log["loss"])<1e-5
                weight=.25 if g=="T12" else REFERENCE[g]
                for field in ("mean","std"):
                    assert pilot["stats"][str(weight)][field]==item[field] and len(item[field])==14
                assert min(item["std"])>0
            prior={.25:"G6",.125:"G6Half",0.:"G6Zero"}[REFERENCE[g]] if g in DG[4:] else g
            for a in ("off","pred"):
                metrics=row[a]
                assert len(metrics["by_root"])==10
                assert abs(sum(metrics["by_root"])/10-metrics["mm"])<.0001
            for metric in ("mm","last","jaw"):
                assert abs(row["off"][metric]-baseline[f"{prior}_{s}"]["pred"][metric])<.0001
            assert row["counts"]==dict(active=1620,attempts=6480,valid=6480,skipped=0)
            assert sum(r["n"] for r in row["sweep"])==6480
        for k in ("init","draw"):
            assert trained["T12_3072"][k]!=trained["T12_3073"][k]
