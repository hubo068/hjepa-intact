"""Preregistered seven-way training plus a paired causal replacement of the skill clock."""
from pathlib import Path
import sys,random
from protocol72 import ROOT,contract,node,run_many,digest,load
from baseline62 import save
from schedule68 import sort,finished
import pilot72 as P

ID="v055i_screen"
OUT=ROOT/"runs"/ID
WEIGHTS="runs/v055i_risk/switch74.pt"
GROUPS=["BC","I00","Latent","Inv","Blind","Fwd","Split"]
SEEDS=[721,722,723,724,725]
TESTS="Split-BC I00-BC Split-I00 Latent-I00 Inv-I00 Blind-Inv Blind-Latent Fwd-Latent Split-Blind Split-Fwd Split-Inv Fwd-I00".split()
ORDER=720518


def local_dependencies(paths):
    """Freeze transitive project imports as well as direct entry points."""
    import ast
    pending={p for p in paths if p.startswith("src/") and p.endswith(".py")}
    pending.update(("src/screen72.py","src/protocol72.py"))
    seen=set()
    while pending:
        path=pending.pop()
        tree=ast.parse((ROOT/path).read_text(encoding="utf-8-sig"))
        seen.add(path)
        for node_ in ast.walk(tree):
            names=[]
            if isinstance(node_,ast.Import):
                names=[a.name for a in node_.names]
            if isinstance(node_,ast.ImportFrom) and node_.module:
                names=[node_.module]
            for name in names:
                p="src/"+name.split(".")[0]+".py"
                if p not in seen and (ROOT/p).is_file():
                    pending.add(p)
    return sorted(seen)


def design():
    inputs=P.inputs()+["src/"+x for x in ("opening79.py","test_opening79.py","score_screen72.py","switch78.py","probe78.py","launch78.sh","test_switch78.py","switch74.py","replay72.py","teacher73.py","collect73.py",
             "stats76.py","test_stats76.py","predict69.py","score51.py","objects68.py","auditbase62.py")]
    inputs+=[WEIGHTS,"runs/v055i_risk/summary74.json","runs/v055i_retry/summary.json","logs/v055i_retry.json",
             "runs/v055i_pilot/summary.json","runs/v055i_pilot/schedule.json"]
    for name in ["pilot","risk","retry"]:
        state=load(ROOT/f"runs/research/v055i_{name}/state.json")
        assert state["status"]=="done" and "verify" in state["accepted"]
        inputs+=[f"runs/research/v055i_{name}/state.json"]
    for i,anchor in enumerate(P.ANCHORS):
        inputs.extend("runs/"+anchor+"/"+k for k in ("tx62.npz","state.npz","config.json","fork.npz"))
        assert load(ROOT/"runs"/anchor/"config.json")["job"]["seeds"]==P.FRESH[10*i:10*i+10]
    for f in ("v055i","v055c"):
        inputs+=sorted(str(x.relative_to(ROOT)) for x in (ROOT/"cache"/f).glob("*.json"))
    for j in load(ROOT/"logs/v055i_retry.json")["jobs"]:
        if j["tag"]!="dev":
            inputs.extend("runs/"+j["run"]+"/"+k for k in ("config.json","state.npz"))
    inputs.extend(local_dependencies(inputs))
    v=load(P.OUT/"summary.json")["choice"]
    assert v in P.PILOT[1:]
    assert load(ROOT/"runs/v055i_retry/summary.json")["train"]["usable"]>0
    items=[[f"{m}_{s}",v,m,s] for s in SEEDS for m in GROUPS]
    return contract(ID,"Isolate latent forward, object, visual inverse and clock replacement in sort_blocks",
          inputs,[node("unit",[]),node("fit",["unit"],updates=31500),
          node("evaluate",["fit"],episodes=2000),node("verify",["evaluate"])],
          variant=v,training=SEEDS,models=items,primary="bridge",panels=P.FRESH,
          groups=GROUPS,tests=TESTS,alpha=.05,paired="50 roots; signs and bootstrap clustered over five repeats",
          secondary="Switch vs same Split, secondary, 250 pairs, event & bridge, no policy intervention",
          controls="fixed colour and arm dispatch. Reference, observation, safety, budget and no recovery common.",
          hypothesis="Isolated latent and inverse improve bridge success, Holm across 12. Object increment separate.",
          budget="900 x 192 for each of 35 fits. 200 ten-slot batches incl 25 Switch. No adaptive expansion.",
          additional="separate train-only opening transition labels, no changes to retry acceptance",
          teacher="112 ordinary, 16 pooled verified corrections, 56 auxiliary, 8 lost, per update",
          selection=digest(P.OUT/"summary.json"),shuffle=ORDER)


def jobs():
    models=P.fits(ID)
    batches=[]
    for key,rec in models.items():
        v,m,t=rec["spec"]
        for panel,anchor in enumerate(P.ANCHORS):
            tag=f"fresh{panel}"
            j=sort(anchor,f"{ID}_{key}_{tag}",m,t,rec["sha"],key,ID,tag)
            j.update(variant=v,method=m)
            batches.append(j)
            if m=="Split":
                batches.append(dict(j,run=f"{ID}_Switch_{t}_{tag}",policy="Switch",
                                    switch=WEIGHTS,switch_sha=digest(ROOT/WEIGHTS)))
    assert len({j["run"] for j in batches})==len(batches)==200
    random.Random(ORDER).shuffle(batches)
    return batches


def execute(stage,plan):
    c=plan["campaign"]
    if stage=="unit":
        import policy72,stats76,switch74,dataset69
        from switch78 import Switch78
        from unittest.mock import patch
        assert tuple(GROUPS)==tuple(policy72.GROUPS)==tuple(stats76.GROUPS)
        assert tuple(SEEDS)==tuple(policy72.SEEDS)==tuple(stats76.TRAINING)
        assert TESTS==["-".join(k) for k in stats76.CONTRASTS]
        run_many([[sys.executable,"-B","-m","unittest","test_feedback72","test_stats76","test_switch78","test_opening79"]],False)
        dev=dataset69.load(["dev"],False)
        before=switch74.score_switch(dev,ROOT/WEIGHTS)
        with patch.object(switch74,"Switch74",Switch78):
            after=switch74.score_switch(dev,ROOT/WEIGHTS)
        assert before["active"]==after["active"]
        import opening79
        extra=opening79.labels()
        r=dict(models=P.prepare(ID,c["models"]),original=before,bounded=after,opening=extra)
        save(OUT/"opening.json",extra)
        save(OUT/"skill.json",r)
        return r
    if stage=="fit":
        run_many([[sys.executable,"-B","-u","src/opening79.py",ID,str(r)] for r in range(4)])
        records=P.fits(ID)
        assert len(records)==35 and all(v["repeat_samples"]>0 for v in records.values())
        return records
    if stage=="evaluate":
        batch=jobs()
        save(OUT/"schedule.json",batch)
        run_many([["bash","src/launch78.sh",str(i),ID] for i in range(4)])
        assert load(OUT/"schedule.json")==batch and all(finished(j) for j in batch)
        return dict(finished=len(batch),schedule=digest(OUT/"schedule.json"))
    assert stage=="verify" and load(OUT/"schedule.json")==jobs()
    return verify()


def verify():
    import stats76
    import replay72
    from switch78 import Switch78
    replay72.Switch74=Switch78
    from replay72 import replay
    from score_screen72 import results
    schedule=load(OUT/"schedule.json")
    assert schedule==jobs() and all(finished(j) for j in schedule)
    records=[]
    masks={}
    actor={}
    import numpy as np
    from net65 import INPUT
    for i,j in enumerate(sorted(schedule,key=lambda r:(r["key"],r["panel"],r["policy"]))):
        if j["anchor"] not in masks:
            with np.load(ROOT/"runs"/j["run"]/"deployed.npz") as h:
                masks[j["anchor"]]={k:h[k][:,0].copy() for k in INPUT}
        file=OUT/(j["run"]+".json")
        if file.exists():
            row=load(file)
            assert row["job"]==j["run"]
            for k,h in row["source"].items():assert digest(ROOT/"runs"/j["run"]/k)==h
        else:
            row=replay(j,actor,masks)
            save(file,row)
        records.append(row)
        if not i%5:print("Checked",i+1,len(schedule),j["run"],flush=True)
    return results(OUT,schedule,records)
