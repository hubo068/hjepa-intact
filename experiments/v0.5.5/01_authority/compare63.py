"""Post hoc description of the same 20 engineering roots. No sample selection."""
import argparse
import json
from pathlib import Path
import numpy as np

from baseline62 import SEEDS,digest,save
from release63 import MASKS,read


def paired(a,b):
    if len(a)!=len(b) or not len(a):raise ValueError("unpaired")
    x=np.asarray(b,np.int8)-np.asarray(a,np.int8)
    changed=np.flatnonzero(x)
    delta=x.mean()
    ci=np.quantile(x[np.random.default_rng(63001).integers(len(x),size=(20000,len(x)))].mean(1),[.025,.975])
    return dict(delta=float(delta),ci=ci.tolist(),wins=int((x==1).sum()),losses=int((x==-1).sum()),
                ties=int((x==0).sum()),changed=changed.tolist())


def collect(names):
    root=Path("runs")
    a=read(root/"v055a_report"/"episodes.json")
    keys=["native","passed","strict","home"]
    if [r["seed"] for r in a]!=SEEDS:raise ValueError("A layout order")
    out={}
    for tag in ["v055a",*names]:
        d=root/(tag+"_report")
        spec=read(d/"summary.json")
        kind=spec["protocol"].get("release","A")
        rows=read(d/"episodes.json")
        if [r["seed"] for r in rows]!=SEEDS or kind in out:raise ValueError("B pairing")
        for i,base in enumerate(spec["protocol"]["batches"]):
            job=read(root/(base+"_sort")/"config.json")["job"]
            ref=read(root/f"v055a_{i:02}_sort"/"config.json")["job"]
            if {k:v for k,v in job.items() if k!="release"}!=ref:raise ValueError("start mismatch")
            if kind!="A" and job["release"]!=kind:raise ValueError("mode")
        with np.load(d/"packets.npz") as p:
            valid=p["actor_valid"]
            assert not valid[...,:7].any()
            changes=np.abs(p["safety_projected"]-p["rule_modified"])
            changed=p["safety_mask"]
            magnitude=[float(changes[...,j][changed[...,j]].mean()) if changed[...,j].any() else None for j in range(14)]
            diff=p["state_measured"]-p["command_sent"]
            diff=np.linalg.norm(diff[...,7:10],axis=-1)[valid[...,7]]*1.e3
            audit=dict(safety_magnitude=magnitude,mean_tracking_mm=float(diff.mean()),p95_mm=float(np.quantile(diff,.95)))
            if kind!="A":
                lo,hi,t=MASKS[kind]
                scope=(slice(None),slice(None),slice(t,None),slice(7+lo,7+hi))
                mask=valid[scope]
                assert mask.any()
                audit.update(released_cells=int(mask.sum()),
                             post_guard=int(p["override_mask"][scope].sum()),
                             final_changed=int(p["net_mask"][scope].sum()))
        n=lambda k:sum(int(r[k]) for r in rows)
        assert all(n(k)==spec[k] for k in keys)
        pairs={k:paired([r[k] for r in a],[r[k] for r in rows]) for k in keys}
        for k in keys:
            pairs[k]["changed"]=[SEEDS[i] for i in pairs[k]["changed"]]
        out[kind]=dict(tag=tag,summary=digest(d/"summary.json"),audit=audit,pairs=pairs,
            evidence={c:{k:sum(int(r["pieces"][c][k]) for r in rows)
                         for k in ("target","pickup","transport","passed","evidence")}
                      for c in ("red","yellow","green")})
    if set(out)!={"A",*MASKS}:raise ValueError("missing expected comparison")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tags",nargs="*",default=["v055b_"+k for k in MASKS])
    result=collect(p.parse_args().tags)
    save(Path("runs/v055b_comparison.json"),result)
    print({k:v["pairs"]["passed"] for k,v in result.items()})
