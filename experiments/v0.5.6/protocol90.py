"""Small reproductions and paired runs with explicit wall-time and GPU caps."""
import os
import sys
from pathlib import Path
import protocol81 as p
from protocol81 import ROOT,digest,load,run_many
from original90 import AUTHOR,FILES,COMMIT,check90
from confirm82 import artifact

CORE="v056_core90"
PUSH="v056_push90"
MAP={CORE:"protocol90",PUSH:"pushrun90","v056_fit92":"fitrun92",
     "v056_roots93":"rootrun93","v056_pair93":"pairrun93"}
LIMIT={CORE:0,PUSH:1800,"v056_fit92":14400,"v056_roots93":1200,"v056_pair93":34800}
assert sum(LIMIT.values())<=16*3600
VERSION="28219009e76578824152be913dcef5ea7ed9a66e"


def bounded(commands,seconds):
    assert seconds>=30 and len(commands)*seconds<=LIMIT[os.environ["HJ_RUN_ID"]]
    run_many([["timeout","-k","5",str(seconds-5),*cmd] for cmd in commands])


def contract(run,files,costs,objective,**protocol):
    check90()
    files=list(files)+["src/protocol90.py","src/original90.py"]+[str(AUTHOR/f) for f in FILES]
    if run!=CORE:
        assert artifact(CORE,"verify")["version"]==COMMIT
        files+=["runs/research/"+CORE+"/"+f for f in ("plan.json","state.json","attempts/verify/1/out/result.json")]
    assert sum(v.get("gpu_seconds",0) for v in costs.values())==LIMIT[run]
    plan=p.campaign(run,files,costs,objective,**protocol)
    plan["campaign"].update(prior=VERSION,author_revision=COMMIT,total_gpu_seconds_cap=57600,
           allocation=LIMIT,blind_access=False,slot_limit=4,episode_limit=480,
           failure="Scientific failures retained. No resampling. No repeated successful stage.")
    for t in plan["tasks"]:
        t["script"]="src/protocol90.py"
    return plan


def design():
    return contract(CORE,["src/test_original90.py"],dict(unit={},pilot={},fit={},evaluate={},verify={}),
          "Check pinned author functions and v2 gradients before adaptation",
          hypothesis="Independent implementation agrees on the seven transitions and the five-block rollout",
          criterion="Match forward and actor values and gradients. Perturbation leaves block 1 unchanged, changes continuation.")


def execute(stage,plan):
    import torch
    import transformers
    import original90 as o
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_original90"]],False)
        return dict(tests=3)
    torch.manual_seed(3072)
    m=o.build90(10,vision=True).eval()
    n=sum(v.numel() for v in m.parameters())
    actor=sum(v.numel() for v in m.intent_actor.parameters())
    assert actor==2913300 and n==20947778
    with torch.no_grad():
        z,g=torch.randn(2,5,192)
        prev=torch.randn(5,10)
        direct,states=o.direct90(m,z,g,prev)
        other,_=o.direct90(m,z,g,prev,"permute")
        delta=(direct-other).abs().amax((0,2)).tolist()
        assert delta[0]==0 and min(delta[1:])>0
    return dict(version=COMMIT,total=n,actor=actor,torch=str(torch.__version__),
                transformers=transformers.__version__,perturbation=delta,training_updates=0)


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    p.STUDIES.update(MAP)
    p.main(sys.argv[1:])
