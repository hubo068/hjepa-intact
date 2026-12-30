"""Pilot on the existing 70 training and 10 development roots only."""
from pathlib import Path
import sys
from protocol81 import ROOT,campaign,load,digest,run_many
from policy84 import CONFIG,Motion,STEPS,SEED,fit_observer,assess
from baseline62 import save
from pilot72 import inputs

ID="v056_motion84"
OUT=ROOT/"runs"/ID
WEIGHTS=ROOT/"weights"/ID


def design():
    extra=["src/"+k+".py" for k in ("policy84","opening79","collect73","test_motion84","fit72")]
    extra.extend(["runs/v055i_screen/opening.json","runs/v055i_retry/summary.json","logs/v055i_retry.json",
                  "runs/research/v055i_screen/attempts/unit/1/out/result.json"])
    for d in ("v055i","v055c"):
        extra.extend(str(p.relative_to(ROOT)) for p in (ROOT/"cache"/d).glob("*.json"))
    return campaign(ID,inputs()+extra,dict(unit={},pilot={"updates":STEPS},
       fit={"updates":900*len(CONFIG)},evaluate={},verify={}),
       "Remove fitted trajectories and fixed within-dispatch clocks in a matched pilot",
       hypothesis="Current motion and goal relationships support prediction of progress and motor commands",
       criterion="Held-out dev action errors and observer confusion, followed by separately locked continuous event trials. No cherry picking.",
       groups=list(CONFIG),variants={k:list(v) for k,v in CONFIG.items()},batch=192,seed=SEED,
       validation=load(ROOT/"logs/v055c_design.json")["seeds"]["dev"],
       controls="same 210 episodes on training roots, old teach masks plus 19 archived transition corrections",
       observer="1500 x 192, seed 840, shared four-skill, phase, causal holding and motor prior heads")


def inputs84():
    import fit72,opening79
    from confirm82 import artifact
    data,prior=fit72.samples(True)
    extra=load(ROOT/"runs/v055i_screen/opening.json")
    assert extra==artifact("v055i_screen","unit")["opening"]
    opening79.extend(data,extra)
    valid=fit72.ds.load(["dev"],False)
    assert not set(valid["seed"])&set(data["seed"])
    assert fit72.ds.report(data)["corrections"]==3444
    return data,prior,valid


def initial(label,prior):
    import torch
    torch.manual_seed(SEED)
    m=Motion(label)
    m.beta.copy_(torch.from_numpy(prior))
    m.observer.load_state_dict(torch.load(WEIGHTS/"observer.pt",map_location="cpu",weights_only=True))
    return m


def fit(rank):
    import torch
    import fit72 as f
    data,prior,valid=inputs84()
    tr=f.ds.tensors(data)
    draws,sample=f.ds.indices(data,SEED)
    for label in list(CONFIG)[rank::4]:
        m=initial(label,prior)
        init=f.initialization(m)
        log=f.optimize(m.cuda(),tr,draws,SEED)
        path=WEIGHTS/(label+".pt")
        with path.open("xb") as fd:torch.save(m.state_dict(),fd)
        save(OUT/(label+".json"),dict(method=m.method,seed=SEED,sha=digest(path),draw=sample,init=init,
             gradients=log,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
        print("fit",label,flush=True)


def records():
    group={}
    for label in CONFIG:
        r=load(OUT/(label+".json"))
        assert r["sha"]==digest(WEIGHTS/(label+".pt")) and r["seed"]==SEED
        assert r["method"]==CONFIG[label][2] and r["gradients"][-1]["step"]==900
        group[label]=r
    assert len({(v["draw"],v["init"]) for v in group.values()})==1
    return group


def execute(stage,plan):
    import torch
    import fit72 as f
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_motion84","test_opening79"]],False)
        return dict(tests=True)
    if stage=="pilot":
        data,_,valid=inputs84()
        OUT.mkdir()
        WEIGHTS.mkdir()
        m,r=fit_observer(data)
        with (WEIGHTS/"observer.pt").open("xb") as fd:torch.save(m.state_dict(),fd)
        r.update(sha=digest(WEIGHTS/"observer.pt"),dev=assess(m,valid),counts=f.ds.report(data))
        return r
    if stage=="fit":
        run_many([[sys.executable,"-B","-u","src/motion84.py",str(i)] for i in range(4)])
        return records()
    data,prior,valid=inputs84()
    x=f.ds.tensors(valid,"cpu")
    report={}
    for label,r in records().items():
        m=initial(label,prior)
        assert f.initialization(m)==r["init"]
        m.load_state_dict(torch.load(WEIGHTS/(label+".pt"),map_location="cpu",weights_only=True))
        metric=f.scores(valid,f.evaluate(m,x,valid))
        report[label]=dict(offline=metric,sha=r["sha"],observer=assess(m.observer,valid))
    if stage=="verify":
        assert report==load(OUT/"offline.json")
    else:
        assert stage=="evaluate"
        save(OUT/"offline.json",report)
    return report


if __name__=="__main__":
    fit(int(sys.argv[1]))
