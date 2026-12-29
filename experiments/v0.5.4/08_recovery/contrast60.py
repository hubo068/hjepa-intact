"""Descriptive diagnostics only. No extra decisions on the primary test family."""
from collections import Counter
import csv
from pathlib import Path
import sys
import numpy as np
from labels60 import read
from study60 import D, STEM, save
from value60 import Value60
from actions60 import NAMES


def behavior(root):
    # Identical triggers evaluated side by side with no deployment changes.
    records=read(D/(STEM+"_data")/"audit.json")
    examples=[read_line(s) for s in (D/(STEM+"_data")/"trainval.jsonl").read_text().splitlines()]
    assert [r["id"] for r in records]==[x["id"] for x in examples]
    models={k:Value60(Path("weights")/STEM/(k+".npz")) for k in ("obs","intact")}
    result={}
    for split in ("train","val"):
        part=[(r,x) for r,x in zip(records,examples) if r["split"]==split]
        out={}
        for scope in ("all","alerts","natural","injected","held","empty","slip","dip","unknown"):
            def include(r):
                if scope=="all":return True
                if scope=="alerts":return r["alert"]
                if scope in ("natural","injected"):return (r["injection"]=="none")==(scope=="natural")
                return r["truth"]==scope
            rows=[(r,x) for r,x in part if include(r)]
            if not rows:continue
            opts={"obs":[],"intact":[],"fixed":[]}
            y=np.asarray([r["success"] for r,_ in rows])
            cost=np.asarray([r["cost"] for r,_ in rows])
            for r,x in rows:
                for m,model in models.items():
                    opts[m].append(model.predict(x["x"],x["actor"])["action"])
                opts["fixed"].append(2 if r["label"] in ("slip","empty") else 1 if r["label"]=="dip" else 0)
            summary=dict(n=len(rows),layouts=len({r["seed"] for r,_ in rows}),
                         successes=y.sum(0).tolist(),steps=cost.mean(0).tolist(),
                         hardest=int((y.sum(1)==0).sum()),solvable=int(y.any(1).sum()))
            for key,actions in opts.items():
                ix=np.arange(len(rows)),actions
                summary[key]=dict(passed=int(y[ix].sum()),cost=float(cost[ix].mean()),
                                  chosen=Counter(NAMES[i] for i in actions))
            out[scope]=summary
        result[split]=out
    save(root/"branches.json",result)


def read_line(s):
    import json
    return json.loads(s)


def flips(root):
    rows=list(csv.DictReader((root/"episodes.csv").open()))
    table={(v["method"],v["seed"]):v for v in rows}
    ids=sorted({r["seed"] for r in rows})
    assert len(ids)==40 and len(table)==240
    results={}
    for a,b in (("old","fixed"),("fixed","guard"),("guard","obs"),("guard","intact"),
                ("off","intact"),("obs","intact")):
        out=[]
        for seed in ids:
            x,y=table[a,seed],table[b,seed]
            def changed(r):return any(r[k+"_action"] in ("regrab","relift") for k in ("red","yellow","green"))
            def actions(r):return [r[k+"_action"] for k in ("red","yellow","green")]
            out.append(dict(seed=int(seed),diff=int(y["passed"]=="True")-int(x["passed"]=="True"),
                       actions_changed=actions(x)!=actions(y),either_intervened=changed(x) or changed(y),
                       protection=int(int(y["sep_steps"])>0)-int(int(x["sep_steps"])>0)))
        results[b+"_minus_"+a]=dict(
            wins=sum(v["diff"]>0 for v in out),losses=sum(v["diff"]<0 for v in out),
            switches=sum(v["actions_changed"] for v in out),
            flips_no_intervention=sum(bool(v["diff"]) and not v["either_intervened"] for v in out),
            flips_same_actions=sum(bool(v["diff"]) and not v["actions_changed"] for v in out),
            new_protection=sum(v["protection"]>0 for v in out),
            removed_protection=sum(v["protection"]<0 for v in out),rows=out)
    save(root/"flips.json",results)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    behavior(folder)
    flips(folder)
