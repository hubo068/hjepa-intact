"""Historical temporal predictors and causal no-noise decoder checks, CPU only."""
from pathlib import Path
import sys,os,subprocess
from protocol72 import contract,node,ROOT,digest,load
import branch74
import pilot72 as P
from baseline62 import save

ID="v055i_switch"
OUT=ROOT/"runs"/ID
SIGNAL=ROOT/"runs/v055i_signal"


def design():
    inputs=branch74.design()["inputs"]+P.inputs()
    inputs+=["src/signal77.py","src/test_signal77.py","runs/v055i_risk/switch74.pt",
             "runs/v055i_risk/summary74.json","runs/v055i_pilot/models.json","src/replay72.py"]
    for k in P.PILOT:
        inputs+=["weights/v055i_pilot/"+k+".pt","runs/v055i_pilot/"+k+".json"]
    return contract(ID,"Compare learned switches on dev and train a longer-context risk detector.",
            inputs,[node("unit",[]),node("fit",["unit"],trees=1344),node("verify",["fit"])],
            training="7 training-only folds, 3 classifiers x 64 trees, only 70 original train roots",
            criterion="all-active 20-step false alarms <=1/episode. No threshold selection on evaluations.",
            timing="noiseless re-decode of the identical actor and causal observations at alternate origins",
            controls="same dev10 and matched split. Unmodified decisions are model outputs. Offline only.")


def diagnostic():
    import numpy as np
    import torch
    import dataset69 as ds
    import fit65
    from policy72 import Feedback,VAR
    from switch74 import score_switch
    r=ds.load(["dev"],False)
    x=ds.tensors(r,"cpu")
    stats={}
    for name,row in P.fits(P.ID).items():
        m=Feedback(name,"Split")
        m.load_state_dict(torch.load(ROOT/"weights"/P.ID/(name+".pt"),map_location="cpu",weights_only=True))
        stats[name]={}
        for key,(alpha,observed) in VAR.items():
            m.mix,m.measured=alpha,observed
            y=fit65.evaluate(m,x,r)
            values=fit65.scores(r,y)
            stats[name][key]={k:values[k] for k in ("xyz_mm","hold","jaw","fifth")}
    return dict(origin=stats,progress=score_switch(r,ROOT/"runs/v055i_risk/switch74.pt"))


def execute(stage,plan):
    def call(*args):
        subprocess.run([sys.executable,"-B",*args],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
    if stage=="unit":
        call("-m","unittest","test_signal77")
        OUT.mkdir()
        return dict(unit=True)
    path=OUT/"causal.json"
    if stage=="fit":
        save(path,diagnostic())
        call("src/signal77.py","--out",str(SIGNAL))
    else:
        assert stage=="verify"
        assert load(path)==diagnostic()
        call("src/signal77.py","--out",str(SIGNAL),"--verify")
    return dict(origin=digest(path),signal=digest(SIGNAL/"summary77.json"))
