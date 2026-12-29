"""Read-only cross-check of private outputs and counts for the two report panels.

Run with the project environment from either the A10 root or local results/
using the runs/ path as argument. No access to the training corpus is needed.
"""
import json
import sys
from pathlib import Path

from pairs65 import analyze
from panel66 import counts, PRIMARY, EXTRA


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def identity(row):
    return row["group"],row["training"],row["seed"]


def detail(rows):
    blocks = [p for r in rows for p in r["colors"].values()]
    return dict(total=len(rows), native=sum(r["native"] for r in rows),
                final=sum(r["passed"] for r in rows), bridge=sum(r["bridge"] for r in rows),
                event=sum(r["event"] for r in rows),
                continuous=sum(r["bridge"] and r["event"] and
                               all(p["steady"] for p in r["colors"].values()) for r in rows),
                close=sum(p["limit"] is not None for p in blocks),
                dips=sum(p["dip"] is not None for p in blocks),
                lost=sum(p["slip"] is not None for p in blocks),
                raised=sum(p["proof"] is not None for p in blocks),
                steady=sum(p["steady"] for p in blocks))


def contrast(rows, ref):
    baseline = {r["seed"]:r for r in ref}
    assert len(baseline)==len(rows)==len(set(r["seed"] for r in rows))==20
    assert all(r["training"]==651 for r in ref+rows)
    a = [r["seed"] for r in rows if r["bridge"] and not baseline[r["seed"]]["bridge"]]
    b = [r["seed"] for r in rows if not r["bridge"] and baseline[r["seed"]]["bridge"]]
    assert detail(rows)["bridge"]-detail(ref)["bridge"] == len(a)-len(b)
    return dict(won=a,lost=b)


def verify(root):
    s = read(root/"v055d_report/summary.json")
    rows = read(root/"v055d_report/rows.json")
    extra = read(root/"v055d_evidence/evidence.json")
    regression = read(root/"v055d_regression.json")
    trial = read(root/"v055e_margin/analysis.json")
    primary = trial["primary"]["rows"]
    appendix = trial["new"]["rows"]
    assert len(rows)==len(primary)==len(extra["rows"])==480
    assert len(regression["rows"])==40 and len(appendix)==160
    seed_sets = [{r["seed"] for r in batch} for batch in (rows,regression["rows"],appendix)]
    a,b,c = seed_sets
    assert len(a)==20 and len(b)==10 and len(c)==40 and a<=c and not b&c
    assert {r["seed"] for r in appendix if r["panel"].startswith("new")}==c-a
    assert counts(s,rows).keys()==set(PRIMARY+EXTRA)
    for family, batch in (("main",[r for r in rows if r["group"] in PRIMARY]),
                          ("aux",[r for r in rows if r["training"]==651])):
        out = analyze(batch,[key.split("-") for key in s[family]["tests"]])
        for field in ("counts","groups","seeds","keys","pairs","layouts"):
            assert out[field]==s[family][field]
        for label, result in out["tests"].items():
            check = s[family]["tests"][label]
            for field in ("votes","wins","losses","ties","changed","method"):
                assert result[field]==check[field]
            for field in ("delta","p","holm"):
                assert abs(result[field]-check[field])<1.e-10
            assert all(abs(v-w)<1.e-10 for v,w in zip(result["ci"],check["ci"]))
    main = {identity(r):r for r in primary}
    audit = {identity(r):r for r in extra["rows"]}
    assert len(main)==len(audit)==480
    for r in rows:
        x,y = main[identity(r)],audit[identity(r)]
        assert all(x[k]==r[k] for k in ("bridge","event","passed","native"))
        for color,p in r["pieces"].items():
            u,v = x["colors"][color],y["colors"][color]
            assert p["first_proof"]==u["proof"] and v["proof"]==(u["proof"] is not None)
            assert p["first_dip"]==u["dip"] and p["first_slip"]==u["slip"]
            assert u["steady"]==v["steady"]
    for g in PRIMARY+EXTRA:
        print("screen",g,detail([r for r in primary if r["group"]==g]))
    for kind,groups in (("screen",("Affine","BC","I11","Split")),("new",("BC","Split"))):
        for g in groups:
            data = [r for r in appendix if r["panel"].startswith(kind) and r["group"]==g]
            old = ([r for r in primary if r["training"]==651 and r["group"]==g]
                   if kind=="screen" else [r for r in data if not r["adjusted"]])
            new = [r for r in data if r["adjusted"]]
            print(kind,g,detail(old),detail(new),contrast(new,old))
    print("independent layout counts",len(a),len(b),len(c-a),"verified")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
