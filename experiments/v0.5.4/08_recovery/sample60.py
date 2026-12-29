"""Mine observed decisions, keep all three counterfactuals in one partition."""
from collections import Counter
import json
import numpy as np
from loss60 import Loss60
from actions60 import features, side, carry
from obscheck59 import reference
from study60 import D, L, name, digest, save, publish


def replay(c, checks):
    observer=Loss60(int(c!=1),c)
    out=[]
    for u,r in enumerate(checks):
        assert r["u"]==u
        e=r["evidence"]
        gap=e["gap_mm"] if e["gap_mm"] is not None else 150.
        v=observer._update(u,e["height_mm"],e["jaw"],e["front_score"],gap,e["nearest_mm"],
                           e["offset_y_mm"],e["pad"],e["edge"],e["wrist_valid"])
        assert v["evidence"]["base_label"]==e.get("base_label",r["label"])
        out.append(v)
    return out


def choices(folder):
    cfg=json.loads((folder/"config.json").read_text())
    j=cfg["job"]
    assert (j["op"]=="collect" or j.get("method")=="off") and not j["recover"]
    out=[]
    tr=[[] for _ in range(10)]
    for line in (folder/"trace.jsonl").read_text().splitlines():
        r=json.loads(line)
        tr[r["i"]].append(r)
    with np.load(folder/"state.npz") as z:
        arm=z["arm"];objects=z["objects"];cmd=z["commands"];req=z["request"]
    assert len(arm)==590
    for i,trace in enumerate(tr):
        cases=[]
        assert len(trace)==118
        for c,col in enumerate(("red","yellow","green")):
            start=4+28*c
            base=next(v for v in trace[start]["meta"]["active"] if v["c"]==c)
            if "goal" not in base:continue
            block=objects[:,i,cfg["objects"].index(col+"_brick")]
            checks=replay(c,[v for r in trace for v in r["meta"]["checks"] if v["c"]==c])
            assert len(checks)==33
            # Earlier risk receives the same priority as it does at deployment.
            # No outcome or physical supervision is used to choose a time.
            hit=next((u for u in range(23,33) if checks[u]["recover"] or checks[u]["label"]=="dip"),None)
            u=hit if hit is not None else 23+(i+3*c)%7
            q=start+u
            v=checks[u]
            sl=side(c)
            prev=cmd[5*(start+23)-1,i,sl]
            last=cmd[5*q-1,i]
            goal=base["goal"]
            home=np.array(cfg["home"][i])
            expect=carry(prev,home[sl],c,goal,u,False)
            np.testing.assert_allclose(expect,req[5*q:5*q+len(expect),i,sl],atol=1e-6,rtol=0)
            state=np.array(trace[q]["obs"])
            np.testing.assert_allclose(state,arm[5*q-1,i],atol=1.e-6)
            x=features(c,u,checks[:u+1],state,goal)
            truth=reference(arm[:,i],block,c,q,28*c)
            case=dict(seed=j["seeds"][i],slot=i,c=c,q=q,goal=goal,base=prev.tolist(),last=last.tolist(),
                      home=home.tolist(),label=v["label"],alert=hit is not None,x=x,truth=truth["truth"],
                      injection=trace[start+17]["meta"].get("challenge",[None,"none"])[1])
            cases.append(case)
        # At most two distinct colors per rollout/slot. Prefer all alerts;
        # use a rotating order on ties. The held controls are intentional.
        if j.get("method")=="off":
            cases=[r for r in cases if r["alert"]]
            cases.sort(key=lambda r:r["q"])
        else:
            cases.sort(key=lambda r:(not r["alert"], (r["c"]+i+int(j["perturb"]))%3))
        out.append(cases)
    return out


def prepare(k, first, runs=None):
    jobs=[]
    for g in range(4):
        src=runs[g] if runs else name(g,k)
        assert (L/(src+".exit")).read_text().strip()=="0"
        folder=D/src
        cfg=json.loads((folder/"config.json").read_text())
        choices_by_slot=choices(folder)
        for rank in (0,1):
            rows=[a[rank] if len(a)>rank else None for a in choices_by_slot]
            files=["config.json","state.npz","trace.jsonl"]
            for q in sorted({v["q"] for v in rows if v}):
                files.extend([f"fork_{q}.npz",f"code_{q}.npz"])
            j=dict(mode="sort",op="branches",parent=src,rank=rank,seeds=cfg["job"]["seeds"],
                   split=cfg["job"]["split"],cases=rows,hashes={f:digest(folder/f) for f in files})
            jobs.append((g,first+rank,j))
            print(g,rank,Counter((a["label"],a["truth"]) for a in rows if a))
    publish(f"branches{k}",jobs)


if __name__=="__main__":
    import sys
    prepare(int(sys.argv[1]),int(sys.argv[2]))
