"""Offline outcomes and costs of the three executed interventions."""
from collections import Counter
from pathlib import Path
import csv, json, sys
import numpy as np
from measure57 import xyz, _tcp, sustained
from pick51 import project
from actions60 import NAMES, side
from study60 import D,L,STEM,digest,save


def read(p):return json.loads(p.read_text())


def final(block,paper,hand):
    dist=np.linalg.norm(xyz(block,.020)-_tcp(hand),axis=1)
    b=block[-25:,:3]
    drift=float(np.linalg.norm(b[:,None]-b[None],axis=2).max()*1000)
    inside=bool((np.abs(b-paper[-25:,:3])<[.08,.12,.04]).all() and
                (np.linalg.norm(block[-25:,7:10],axis=1)<.5).all())
    stable=inside and drift<=5
    released=bool((dist[-25:]>=.04).all() and (hand[-25:,6]>4.).all())
    return dict(stable=stable,released=released,drift=drift,passed=stable and released)


def score(run):
    d=D/run
    assert (L/(run+".exit")).read_text().strip()=="0"
    cfg=read(d/"config.json")
    j=cfg["job"]
    assert j==read(L/(run[:-5]+".json")) and j["op"]=="branches"
    src=D/j["parent"]
    assert all(digest(src/k)==v for k,v in j["hashes"].items())
    rows=j["cases"]
    errors=read(d/"restored.json")
    assert sorted(errors)==sorted(NAMES)
    max_error=max(max(e.values()) for e in errors.values())
    assert max_error<=1.e-4
    with np.load(d/"fork.npz") as f:
        for i,r in enumerate(rows):
            if r is None:continue
            with np.load(src/f"fork_{r['q']}.npz") as a:
                for k in f.files:np.testing.assert_array_equal(f[k][i],a[k][i])
    output={}
    for i,r in enumerate(rows):
        if r is None:continue
        with np.load(src/f"code_{r['q']}.npz") as a:
            packet=int(a["packet"][i])
            assert packet==(-1 if r["c"]==1 else 26+28*r["c"]) and packet<r["q"]
            actor=a["actor"][i].tolist()
            assert bool(np.any(actor))==(r["c"]!=1)
        output[i]=dict(id=run+"_"+str(i),seed=r["seed"],split=j["split"],x=r["x"],actor=actor,
                       feature_q=packet,success=[],cost=[],detail=[],restore_max=max_error,
                       **{k:r[k] for k in ("c","q","label","truth","injection","alert")})
    for choice,key in enumerate(NAMES):
        with np.load(d/(key+"_roll.npz")) as z:
            assert not z["done"].any() and z["commands"].shape==(170,10,14)
            obj=z["objects"];cmd=z["commands"];arm=z["arm"];req=z["request"]
        notes=[json.loads(x) for x in (d/(key+".jsonl")).read_text().splitlines()]
        for i,v in output.items():
            r=rows[i];c=r["c"]
            end=min(170,5*((60 if c==0 else 118)-r["q"]))
            assert end>=120
            logs=[a for a in notes if a["i"]==i]
            assert [a["k"] for a in logs]==list(range(34))
            assert all(a["meta"]["choice"]==choice for a in logs)
            cost=logs[-1]["meta"]["cost"]
            assert 0<cost<=end
            last=np.asarray(r["last"])
            for t in range(0,170,5):
                expected,_=project(last,req[t:t+5,i])
                np.testing.assert_allclose(expected,cmd[t:t+5,i],atol=1e-8,rtol=0.)
                last=expected[-1]
            block=obj[:end,i,cfg["objects"].index(("red","yellow","green")[c]+"_brick")]
            paper=obj[:end,i,cfg["objects"].index(("pink","yellow","green")[c]+"_paper")]
            result=final(block,paper,arm[:end,i,side(c)])
            v["success"].append(int(result["passed"]))
            v["cost"].append(float(cost))
            result.update(end=end,found=bool(logs[4]["note"]["target"]) if choice==2 else None)
            v["detail"].append(result)
    return list(output.values())


def export(out):
    design=read(L/(STEM+"_design.json"))
    data=[]
    for k in (0,1):
        for entry in read(L/(STEM+f"_branches{k}.json"))["jobs"]:
            data.extend(score(entry["name"]))
    assert len({r["id"] for r in data})==len(data)
    for r in data:
        assert r["seed"] in design["train" if r["split"]=="train" else "validation"]
        assert r["seed"] not in design["fresh"]
    out.mkdir(exist_ok=False)
    with (out/"trainval.jsonl").open("x") as fp:
        for r in data:
            print(json.dumps({k:r[k] for k in ("id","seed","split","x","actor","success","cost")},
                             allow_nan=False),file=fp)
    save(out/"audit.json",[{k:v for k,v in r.items() if k not in ("x","actor")} for r in data])
    for split in ("train","val"):
        rows=[r for r in data if r["split"]==split]
        print(split,len(rows),len({r["seed"] for r in rows}),Counter(r["truth"] for r in rows),
              np.sum([r["success"] for r in rows],0),np.mean([r["cost"] for r in rows],0),
              "recovered",sum(r["success"][0]==0 and r["success"][2]==1 for r in rows))


if __name__=="__main__":export(Path(sys.argv[1]))
