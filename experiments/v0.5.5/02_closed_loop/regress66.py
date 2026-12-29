"""Preselected engineering regression. Only the old second panel including 71282981.

No results from here enter the new-layout screen, fitting or model selection.
"""
import os
import sys
from pathlib import Path
import json
import hashlib

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/"logs/v055d_regression.json"
GROUPS=("Affine","BC","I11","Split")


def read(p):
    return json.loads(p.read_text())


def select(rank):
    return [read(OUT)[rank]]


def lock():
    from baseline62 import save,digest
    jobs=read(ROOT/"logs/v055d_screen.json")["batches"]
    anchor="v055a_01_capture"
    d=ROOT/"runs"/anchor
    seeds=read(d/"config.json")["job"]["seeds"]
    assert 71282981 in seeds and 70761763 in seeds
    assert not set(seeds).intersection(s for j in jobs for s in j["seeds"])
    plan=[]
    for group in GROUPS:
        j=next(j for j in jobs if j["policy"]==group and j["training"]==651)
        plan.append(dict(j,panel="regression",run=f"v055d_regress_{group}",anchor=anchor,seeds=seeds,
                         state_sha=digest(d/"state.npz"),tx_sha=digest(d/"tx62.npz"),
                         fork_sha=digest(d/"fork.npz")))
    save(OUT,plan)


def score():
    from audit66 import evaluate,totals
    from baseline62 import save
    result=[evaluate(j) for j in read(OUT)]
    rows=[r for x in result for r in x["rows"]]
    save(ROOT/"runs/v055d_regression.json",dict(rows=rows,totals=totals(rows)))
    print(totals(rows))


if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock()
    elif sys.argv[1]=="score":
        score()
    elif sys.argv[1]=="check":
        import plan66
        assert plan66.done(select(int(sys.argv[2]))[0])
    else:
        import probe66
        import plan66
        plan66.panel=select
        probe66.main()
