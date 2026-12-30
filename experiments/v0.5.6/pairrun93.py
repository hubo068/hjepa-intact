"""Twelve alternatives on identical physical starts, with actual Direct prefixes."""
import random
import sys
from protocol90 import bounded,contract,artifact,ROOT,load,digest,run_many
from rootrun93 import scoped,a,LAYOUTS,CAPTURE,FIT
from robot92 import PAIR,ONLINE,SEEDS,MODE,TESTS,key92
from baseline62 import save
from schedule68 import sort,finished
import stats94
import runtime93
from uses94 import evidence
from sensitivity94 import sensitivity,ds

OUT=ROOT/"runs"/PAIR
SHUFFLE=569302


def jobs():
    fits=artifact(FIT,"fit")
    with scoped():
        batches=a.batches()
        assert artifact(CAPTURE,"verify")==dict(prefix=a.inspect(),roots=LAYOUTS)
    result=[]
    for panel,cap in enumerate(batches):
        for seed in SEEDS:
            for name in ONLINE:
                key=key92(name,seed)
                label=f"{PAIR}_{name}_{seed}_{panel}"
                weight=fits[key]["sha"]
                j=sort(cap["run"],label,name,seed,weight,key,FIT,str(panel))
                assert j["seeds"]==cap["seeds"]
                result.append(dict(j,use=MODE.get(name,"one")))
    random.Random(SHUFFLE).shuffle(result)
    assert len(result)==len(set(j["run"] for j in result))==48
    return result


def design():
    assert (ONLINE,SEEDS,MODE,TESTS)==(stats94.ONLINE,stats94.SEEDS,stats94.MODE,stats94.TESTS)
    files=ds.inputs91()+[runtime93.DEV,"cache/v055c/dino65.pt"]
    for run,stage in ((CAPTURE,"verify"),(FIT,"fit")):
        files.extend("runs/research/"+run+"/"+s for s in
            ("plan.json","state.json",f"attempts/{stage}/1/out/result.json"))
    files.extend("src/"+k for k in ("launch93.sh","probe93.py","audit93.py","live93.py",
         "test_audit93.py","test_robot92.py","test_stats94.py","probe68.py","deploy68.py",
         "sensor65.py","bench58.py","closed65.py","schedule68.py","score65.py","audit66.py","assess67.py"))
    for name,prefix in artifact(CAPTURE,"verify")["prefix"].items():
        d="runs/"+name+"/"
        files.extend(d+f for f in prefix)
        files.extend(d+f"{i}_{q:03}_{v}.jpg" for i in range(10) for q in range(5) for v in range(3))
        files.append("logs/"+name+".exit")
    tasks=jobs()
    files.extend("weights/"+FIT+"/"+j["key"]+".pt" for j in tasks)
    for seed in SEEDS:
        files.extend(f"weights/{FIT}/{group}_{seed}.pt" for group in ("PredGoal","NoError","NoGoal"))
    return contract(PAIR,files,dict(unit={},pilot={},fit={},evaluate=dict(episodes=480,gpu_seconds=34800),verify={}),
        "Compare adapted shared INTACT, historical Split family and recurrence under identical safety and time",
        hypothesis="Shared Hand25 improves event vs legacy and removal of auxiliary losses. Recurrent vs copied states improve the two-packet policy.",
        criterion="All 480 assigned including failures. Positive event contrast only at Holm p<.05. No optional stopping.",
        primary="event",tests=list(TESTS),alpha=.05,groups=list(ONLINE),training=list(SEEDS),
        layouts=LAYOUTS,jobs=tasks,shuffle=SHUFFLE,statistics="Two-sided exact sign flips and 20000 bootstrap draws on 20 roots",
        deployment="20 settling + 114 x 5. All 70 outputs, Robot actors on CPU incl legacy. GPU DINO, CPU planning. No recovery.",
        reference="Hand25 and fixed dispatch except Abs with no reference. Direct2/Copy2 reuse second normalized residual on updated base.",
        distinction="One-packet online actors do not benefit from inference recursion. Changes of architecture vs legacy are compound.")


def execute(stage,plan):
    requested=plan["campaign"]["jobs"]
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_robot92","test_stats94","test_audit93"]],False)
        return dict(ok=True)
    if stage=="pilot":
        assert artifact(FIT,"evaluate")==artifact(FIT,"verify")
        return runtime93.verify([j for j in requested if j["panel"]=="0"])
    if stage=="fit":
        weights={j["key"]:j["weights"] for j in requested}
        assert len(weights)==20 and all(digest(ROOT/"weights"/FIT/(k+".pt"))==h for k,h in weights.items())
        diagnostics=sensitivity()
        for k,v in diagnostics.items():
            if k!="reference":
                assert abs(v["control"]["xyz"]-artifact(FIT,"verify")[k]["xyz_mm"])<.001
        return dict(updates=0,weights=weights,development=diagnostics)
    if stage=="evaluate":
        OUT.mkdir()
        save(OUT/"schedule.json",requested)
        bounded([["bash","src/launch93.sh",str(i),PAIR] for i in range(4)],8700)
        assert all(finished(j) for j in requested)
        return dict(episodes=480,schedule=digest(OUT/"schedule.json"))
    assert stage=="verify" and load(OUT/"schedule.json")==requested
    from audit93 import verify
    data=verify(requested)
    data["statistics"]=stats94.analyze(data["records"])
    data["second"]=evidence(requested)
    return data
