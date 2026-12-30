"""Bounded, independent evaluation of the frozen 200 ten-slot panels."""
import numpy as np
from baseline62 import save,digest
from stats76 import analyze76,switch76
from pilot72 import FRESH
from science_checks import load


def results(out,schedule,records):
    manifest={j["run"]:j for j in schedule}
    assert len(records)==len(manifest)==len(schedule)==200
    anchors={}
    rows=[]
    for r in records:
        j=manifest.pop(r["job"])
        assert [v["seed"] for v in r["rows"]]==j["seeds"]
        assert all(v["training"]==j["training"] and v["group"]==j["policy"] for v in r["rows"])
        a=tuple(j[k] for k in ("anchor","state_sha","fork_sha","tx_sha"))
        assert anchors.setdefault(j["panel"],a)==a
        rows.extend(r["rows"])
    assert len(anchors)==5 and len(rows)==2000 and not manifest
    main=[v for v in rows if v["group"]!="Switch"]
    split=[r for r in main if r["group"]=="Split"]
    replaced=[r for r in rows if r["group"]=="Switch"]
    stats=analyze76(main,FRESH)
    secondary=switch76(split,replaced,FRESH)
    model={}
    for group in sorted(set(r["group"] for r in rows)):
        rr=[r for r in rows if r["group"]==group]
        batches=[b for b in records if b["rows"][0]["group"]==group]
        pieces=[p for r in rr for p in r["pieces"].values()]
        assert len(rr)==250 and len(pieces)==750 and len(batches)==25
        model[group]=dict(
            trials=len(rr),passed=sum(v["passed"] for v in rr),
            near=sum(bool(v["near"]) for v in rr),min_mm=min(v["min_mm"] for v in rr),
            skill={k:sum(v[k] for v in pieces) for k in
               ("pickup","bridge","event","passed","empty","dip","separated","slip")},
            edits={k:sum(v[k] for v in rr) for k in ("edit_steps","edits","edit_fifth","total","task_edits")},
            wrist_gap_mm=float(np.mean([v["wrist_gap"] for v in rr])),
            latency_batch_ms=np.quantile([t for b in batches for t in b["latency_ms"]],[.5,.95]).tolist(),
            max_actor=max(b["actor"] for b in batches),
            max_native=np.max([b["native_error"] for b in batches],axis=0).tolist(),
            first={k:max(b["first"][k] for b in batches) for k in batches[0]["first"]})
    for key in ("transitions","switch_replica"):
        sub=[b[key] for b in records if key in b]
        assert len(sub)==25
        model["Switch"][key]={k:sum(v[k] for v in sub) for k in sub[0]}
    for f,v in (("rows",rows),("main",stats),("switch",secondary),("profiles",model)):
        dst=out/(f+".json")
        if not dst.exists():save(dst,v)
        assert load(dst)==v
    report=dict(inputs={j["run"]+".json":digest(out/(j["run"]+".json")) for j in schedule},
                scores={f:digest(out/(f+".json")) for f in ("rows","main","switch","profiles")})
    if not (out/"evidence.json").exists():save(out/"evidence.json",report)
    assert load(out/"evidence.json")==report
    return dict(summary=digest(out/"evidence.json"),counts=stats["counts"],clock=secondary["counts"],
                total=len(rows),packets=114*len(rows))
