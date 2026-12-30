"""Exploratory, full denominator V056 dispatch and reference diagnostics."""
import random,sys
from protocol81 import ROOT,load,digest,run_many,campaign
from confirm82 import artifact
from motion84 import CONFIG,SEED
from baseline62 import save
from schedule68 import sort,finished

RUN="v056_control85"
OUT=ROOT/"runs"/RUN
OLD="v055i_screen"
NEW="v056_motion84"
ANCHOR="v055c_dev_capture"
OBSERVER="runs/v055i_risk/switch74.pt"
ROUTES=("FFF","FSF","FFS","SSS","SFS","SSF")
OTHER=("Latent","Inv","Fwd")
GROUPS=list(CONFIG)+["Only25","Refresh"]+list(ROUTES)+list(OTHER)
SHUFFLE=560851


def make():
    fit=artifact(NEW,"fit")
    base=artifact(OLD,"fit")
    steps=[]
    for g in GROUPS:
        if g in ROUTES or g in OTHER:
            method="Split" if g in ROUTES else g
            label=method+"_721"
            directory=OLD
            item=base[label]
            seed=721
        else:
            label="Ref25" if g in ("Only25","Refresh") else g
            directory=NEW
            item=fit[label]
            method=item["method"]
            seed=SEED
        assert digest(ROOT/"weights"/directory/(label+".pt"))==item["sha"]
        j=sort(ANCHOR,RUN+"_"+g,g,seed,item["sha"],label,directory,"dev")
        j.update(method=method)
        if g in ROUTES:
            j.update(route=g,switch=OBSERVER,switch_sha=digest(ROOT/OBSERVER))
        steps.append(j)
    random.Random(SHUFFLE).shuffle(steps)
    return steps


def design():
    a="runs/"+ANCHOR+"/"
    files=[a+f for f in ("state.npz","fork.npz","config.json","tx62.npz")]
    files.extend(a+f"{i}_{q:03}_{v}.jpg" for i in range(10) for q in range(5) for v in range(3))
    files.append("logs/"+ANCHOR+".exit")
    files.extend("src/"+k for k in ("launch85.sh","probe85.py","audit85.py","live85.py",
              "test_control85.py","test_motion84.py","probe68.py","deploy68.py","sensor65.py",
              "bench58.py","closed65.py","schedule68.py"))
    files+=[OBSERVER,"cache/v055c/dino65.pt","runs/v055i_risk/summary74.json",
            "runs/research/"+OLD+"/attempts/fit/1/out/result.json",
            "runs/research/"+NEW+"/attempts/fit/1/out/result.json",
            "runs/research/"+NEW+"/state.json","runs/research/"+NEW+"/plan.json"]
    tasks=make()
    files.extend("weights/"+j["dir"]+"/"+j["key"]+".pt" for j in tasks)
    assert len(tasks)==len(set(GROUPS))==20
    assert tasks[0]["seeds"]==load(ROOT/"logs/v055c_design.json")["seeds"]["dev"]
    return campaign(RUN,files,dict(unit={},pilot={},fit={},evaluate={"episodes":200},verify={}),
        "Full continuous closure after replacing reference or clock. Study route prefixes separately.",
        hypothesis="Observed skill progress and measured origins can maintain transfer events on ten dev roots",
        criterion="Report all 10 per group. Primary event, bridge secondary. No model selection or confirmatory claims.",
        groups=GROUPS,layouts=tasks[0]["seeds"],jobs=tasks,allocation=SHUFFLE,
        routes="Old Split 721, F fixed and S Switch78 assigned separately per color. Record matched prefix count.",
        controls="Seed 841 fixed data and weight initialization for new models, no recovery or time-based overrides",
        diagnostics="Only25 removes actor correction. Refresh replaces detection history. Both separate from dynamics.")


def execute(stage,plan):
    requested=plan["campaign"]["jobs"]
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_motion84","test_control85"]],False)
        return dict(ok=True)
    if stage=="pilot":
        assert artifact(NEW,"evaluate")==artifact(NEW,"verify")
        assert digest(ROOT/OBSERVER)==load(ROOT/"runs/v055i_risk/summary74.json")["files"]["switch74.pt"]
        return dict(offline=digest(ROOT/"runs"/NEW/"offline.json"))
    if stage=="fit":
        return dict(updates=0,weights={j["policy"]:j["weights"] for j in requested})
    if stage=="evaluate":
        OUT.mkdir()
        save(OUT/"schedule.json",requested)
        run_many([["bash","src/launch85.sh",str(i),RUN] for i in range(4)])
        assert all(finished(j) for j in requested)
        return dict(episodes=200,schedule=digest(OUT/"schedule.json"))
    assert stage=="verify" and load(OUT/"schedule.json")==requested
    from audit85 import verify
    return verify(requested)
