"""Independent, preassigned Hand25 check. Reuse exact previously fitted weights."""
import sys
import random
from pathlib import Path
from protocol81 import ROOT,campaign,load,digest,run_many
from anchor81 import RUN as CAPTURE, MODELS,SEEDS,LAYOUTS,batches,inspect
from baseline62 import save
from schedule68 import sort,finished
from stats82 import analyze82

RUN="v056_confirm82"
OUT=ROOT/"runs"/RUN
SOURCE="v055i_screen"
CONTRASTS=["Fwd-I00","Fwd-BC"]
ORDER=560822


def artifact(run,stage):
    d=ROOT/"runs/research"/run
    s=load(d/"state.json")
    assert s["status"]=="done" and s["plan_sha256"]==digest(d/"plan.json")
    a=s["accepted"][stage]
    p=d/a["path"]/"out/result.json"
    assert digest(p)==a["hashes"]["result.json"]
    return load(p)["result"]


def frozen_fits():
    fits=artifact(SOURCE,"fit")
    records={}
    for seed in SEEDS:
        shared=set()
        for group in MODELS:
            label=group+"_"+str(seed)
            r=fits[label]
            assert r["spec"]==["Hand25",group,seed] and r["log"][-1]["step"]==900
            assert r["repeat_samples"]>0 and r["sha"]==digest(ROOT/"weights"/SOURCE/(label+".pt"))
            shared.add((r["init"],r["draw"]))
            for check in r["log"]:
                g=check["gradients"]
                assert g["actor"]>0 and g.get("inverse",0)==0
                assert (g["forward"]>0)==(g["objects"]>0)==(group=="Fwd")
            records[label]={k:r[k] for k in ("spec","init","draw","sha","offline","repeat_samples")}
        assert len(shared)==1
    return records


def design():
    paths=["src/"+p for p in ("anchor81.py","stats82.py","test_stats82.py","launch72.sh","probe72.py",
          "replay72.py","test_feedback72.py","score65.py","assess67.py","audit66.py")]
    paths.extend(["cache/v055c/dino65.pt",f"runs/research/{CAPTURE}/state.json",
            f"runs/research/{CAPTURE}/plan.json",f"runs/research/{CAPTURE}/attempts/verify/1/out/result.json",
            f"runs/research/{SOURCE}/attempts/fit/1/out/result.json"])
    assert artifact(CAPTURE,"verify")==dict(prefix=inspect(),roots=LAYOUTS)
    for anchor,files in inspect().items():
        paths.extend("runs/"+anchor+"/"+k for k in files)
    paths.extend(f"weights/{SOURCE}/{key}.pt" for key in frozen_fits())
    return campaign(RUN,paths,dict(unit={},pilot={},fit={},evaluate={"episodes":len(LAYOUTS)*len(SEEDS)*len(MODELS)},verify={}),
        "Paired audit of the original Hand25 weights on new, disjoint Isaac layouts",
        hypothesis="Fwd improves complete three-object bridge scores vs both I00 and BC",
        criterion="Report each positive Holm p<.05 contrast separately. Secondary event scores do not substitute.",
        layouts=LAYOUTS,training=SEEDS,groups=MODELS,tests=CONTRASTS,primary="bridge",alpha=.05,
        allocation=ORDER,selection="All assigned roots; cluster five repeats by root. 20k bootstrap. No new fit.",
        controls="Hand25, common 20-step prefix, 114 packets, common dispatch and safety, no recovery",
        authority="small independent screen; do not pool with v055i or treat as powered equivalence")


def jobs():
    records=frozen_fits()
    tasks=[]
    for ix,cap in enumerate(batches()):
        for key,r in records.items():
            v,g,t=r["spec"]
            j=sort(cap["run"],RUN+"_"+key+"_"+str(ix),g,t,r["sha"],key,SOURCE,str(ix))
            tasks.append(dict(j,variant=v,method=g))
    random.Random(ORDER).shuffle(tasks)
    return tasks


def audit(jobs):
    from replay72 import replay
    cache,anchors,records={},{},[]
    for i,j in enumerate(sorted(jobs,key=lambda x:(x["key"],x["panel"]))):
        assert finished(j)
        r=replay(j,cache,anchors)
        assert [x["seed"] for x in r["rows"]]==j["seeds"]
        assert all(x["training"]==j["training"] and x["group"]==j["policy"] for x in r["rows"])
        records.append(r)
        print("replayed",i+1,len(jobs),flush=True)
    rows=[x for r in records for x in r["rows"]]
    stat=analyze82(rows,LAYOUTS,SEEDS,MODELS,CONTRASTS)
    assert all(not x["task_edits"] and x["total"]==7980 for x in rows)
    return dict(records=records,statistics=stat)


def execute(stage,plan):
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_stats82","test_feedback72"]],False)
        return dict(checked=True)
    if stage=="pilot":
        assert artifact(CAPTURE,"evaluate")==artifact(CAPTURE,"verify")
        return dict(anchor_version=digest(ROOT/"runs/research"/CAPTURE/"plan.json"),n=len(LAYOUTS))
    if stage=="fit":
        return dict(locked=frozen_fits(),updates=0)
    if stage=="evaluate":
        OUT.mkdir()
        schedule=jobs()
        save(OUT/"schedule.json",schedule)
        run_many([["bash","src/launch72.sh",str(i),RUN] for i in range(4)])
        assert all(finished(j) for j in schedule)
        return dict(schedule=schedule,completed=len(schedule))
    assert stage=="verify"
    schedule=load(OUT/"schedule.json")
    assert schedule==jobs()
    return audit(schedule)
