"""Shadow forecasts on the exact main trajectories. All labels are scoring-only."""
import os,sys
from pathlib import Path
from protocol72 import contract,node,ROOT,load,digest,run_many
from baseline62 import save
import signal77

ID="v055i_score"
OUT=Path("runs/v055i_alarm")
MAIN=Path("runs/v055i_screen")


def design():
    inputs=["src/"+f+".py" for f in ("signal77","test_signal77","metrics74","hazard74","objects68",
             "predict69","switch74","science_checks","score65","score51","net65","sensor65")]
    inputs+=[str(MAIN/f) for f in ("schedule.json","evidence.json","main.json","profiles.json")]
    for label in ("risk","more","signal"):
        base=f"runs/v055i_{label}/"
        inputs.extend(base+f for f in (("signal77.npz","summary77.json") if label=="signal"
                                     else ("hazard74.pt","summary74.json")))
    inputs+=["src/neighbor80.py","src/test_neighbor80.py","src/fit72.py","src/dataset69.py","src/collect73.py",
             "runs/v055i_retry/summary.json","logs/v055i_retry.json"]
    for d in ("v055f","v055c","v055i"):
        inputs.extend(str(p) for p in Path("cache",d).glob("*.json"))
    inputs.extend("src/"+name+".py" for name in ("policy72","control68","dynamics69","intact"))
    inputs.extend(sorted({"weights/v055i_screen/"+j["key"]+".pt"
                  for j in load(MAIN/"schedule.json") if j["policy"]=="Split"}))
    assert load("runs/research/v055i_screen/state.json")["status"]=="done"
    return contract(ID,"Frozen shadow alarms, see all actual failures without corrective action",inputs,
        [node("unit",[]),node("forecast",["unit"]),node("verify",["forecast"])],
        shadow="Original Split at 0.5, plus exploratory 64-neighbour action retrieval with train-only 7-fold cut",
        n=250,primary="20-step future closed separation among currently verified holds",
        criterion="recall positive; <=1 false alarm window per episode among active hands",
        scope="exploratory; no refit, no launch of physics")


def original(jobs):
    """Score the deployed Split object's conditional output at the original 0.5 cutoff.

    No known-hold gate is used. Inputs are restricted to causal observations and
    the just-computed command, without reading its physical consequences.
    """
    import numpy as np
    import torch
    from predict69 import logged,forecast
    from policy72 import Feedback
    from net65 import INPUT
    from metrics74 import score
    torch.set_num_threads(2)
    meta, alarms, events, batches = [], [], [], []
    last=None
    for j in sorted(jobs,key=lambda j:(j["training"],j["run"])):
        path=ROOT/"weights"/j["dir"]/(j["key"]+".pt")
        assert digest(path)==j["weights"] and "switch" not in j and j["policy"]=="Split"
        if path!=last:
            model=Feedback(j["variant"],"Split")
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            model.eval()
            last=path
        d,ev=logged(j)
        b={k:torch.as_tensor(d[k].reshape(-1,*d[k].shape[2:]),
            dtype=torch.long if k in ("ids","skills") else torch.float) for k in INPUT}
        cmd=torch.as_tensor(d["y"].reshape(-1,5,14))
        _,_,loss=forecast(model,b,cmd)
        alarms.append(loss.reshape(10,114,2,2))
        meta.append(dict(seed=np.asarray(j["seeds"]),**{k:d[k] for k in ("ids","object_lost","object_risk")}))
        events.extend(ev)
        batches.append(dict(d,seed=np.asarray(j["seeds"])))
    data={k:np.concatenate([m[k] for m in meta]) for k in meta[0]}
    p=np.concatenate(alarms)
    from neighbor80 import diagnostic
    return score(data,p,np.ones_like(data["ids"],dtype=float),p>=.5,events),diagnostic(batches,events)


def execute(stage,plan):
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_signal77","test_hazard74","test_neighbor80"]],False)
        assert not OUT.exists()
        return dict(unit=True)
    jobs=[j for j in load(MAIN/"schedule.json") if j["policy"]=="Split"]
    checks=load(MAIN/"evidence.json")["inputs"]
    for j in jobs:
        name=j["run"]+".json"
        assert digest(MAIN/name)==checks[name]
        for k,h in load(MAIN/name)["source"].items():assert digest(ROOT/"runs"/j["run"]/k)==h
    assert stage in ("forecast","verify")
    signal77.eval_all(jobs,OUT,stage=="verify")
    raw,neighbor=original(jobs)
    more=load(OUT/"summary_fresh.json")["results"]["More"]["20"]
    assert raw["20"]["risk"]["positives"]==more["risk"]["positives"]
    assert raw["20"]["physical"]["events"]==more["physical"]["events"]
    signal77.verified_json(OUT/"raw_split.json",raw,stage=="verify")
    signal77.verified_json(OUT/"neighbor.json",neighbor,stage=="verify")
    return dict(summary=digest(OUT/"summary_fresh.json"),episodes=len(jobs)*10,original=raw,neighbor=neighbor)
