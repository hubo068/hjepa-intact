"""Development-only decision rule. Never read a fresh episode to select an interface."""
from baseline62 import save,digest
from schedule68 import PILOT, LOCK, LOG, read, ROOT, PROJECT, finished
from control68 import VARIANTS
from audit66 import evaluate,totals
import numpy as np
import sys

CHOICE=LOG/"v055f_selection.json"
CANDIDATES=("Free","Coarse","Delta","Soft","Sense","Blend","Mostly","Hidden","RefN","RefW")
# Retain configurations within one bridge success of the best of ten, excluding
# those with observed separation under 105 mm if a guarded option is available.
def choose(data):
    pool=[g for g in CANDIDATES if data[g]["near"]==0] or list(CANDIDATES)
    goal=max(data[g]["bridge"] for g in pool)
    return next(g for g in pool if data[g]["bridge"]>=goal-1)


def specification():
    return dict(design=digest(LOCK),code=digest(PROJECT/"src/select68.py"),
                prefer=list(CANDIDATES),tolerance=1,screen=40,seeds=[681,682,683,684],
                primary="bridge",factorial=["BC","I00","Fwd","Inv","Split","Blind"],
                control="fixed selection across all methods and all seeds, 590 steps, no recovery",
                planned=[r[-1]["seeds"] for r in read(LOCK)["ranks"]])


def verify_tokens(job):
    from sensor65 import SPAN
    from pilot68 import WEIGHTS
    from control68 import Stage,condition
    import torch
    d=ROOT/job["run"]
    with np.load(d/"deployed.npz") as z, np.load(d/"decisions.npz") as diag:
        stage=Stage()
        stage.load_state_dict(torch.load(WEIGHTS/"stage.pt",map_location="cpu",weights_only=True))
        args=[torch.as_tensor(z[k].reshape(-1,*z[k].shape[2:])) for k in ("robot","prev","ids","skills","goals")]
        args[-1]=args[-1].float()
        expected,skill=condition(VARIANTS[job["policy"]][-1],*args,stage)
        actual=diag["index"]
        diff=np.abs(actual-expected.numpy().reshape(actual.shape))
        if VARIANTS[job["policy"]][-1]!="infer":
            assert not diff.any()
            np.testing.assert_array_equal(diag["unit"],skill.numpy().reshape(actual.shape))
        live=z["ids"]>0
        np.testing.assert_array_equal((actual-1)//SPAN,(z["ids"]-1)//SPAN)
        return dict(active=int(live.sum()),phase_match=int(((actual==z["ids"])&live).sum()),
                    cpu_gpu_mismatch=int((diff>0).sum()))


def summarize(final=True):
    assert read(CHOICE)==specification()
    data={}
    for panel in read(LOCK)["ranks"]:
        for job in panel[:3]:
            assert job["panel"]=="dev"
            if not finished(job):
                if final:raise RuntimeError(job["run"])
                continue
            path=PILOT/(job["run"]+".json")
            if not path.exists():
                save(path,evaluate(job))
            d=read(path)
            rows=d["rows"]
            assert all(digest(ROOT/job["run"]/k)==v for k,v in d["source"].items())
            g=job["policy"]
            data[g]=dict(totals(rows)[g],near=sum(bool(r["near"]) for r in rows),
                  minimum=min(r["min_mm"] for r in rows),
                  edits=sum(r["edit_steps"] for r in rows),
                  pickup=sum(p["pickup"] for r in rows for p in r["pieces"].values()),
                  **verify_tokens(job))
    print({k:[x["bridge"],x["event"],x["near"]] for k,x in data.items()})
    if final:
        assert len(data)==12
        selected=choose(data)
        save(PILOT/"results.json",dict(selection=digest(CHOICE),variant=selected,groups=data))
        print("choice",selected)


if __name__=="__main__":
    if sys.argv[1]=="lock":
        assert not any((LOG/(j["run"]+".exit")).exists() for p in read(LOCK)["ranks"] for j in p[:3])
        save(CHOICE,specification())
    else:summarize(sys.argv[1]=="final")
