"""Additional CPU-only historical shadow diagnostic. Does not select any policy."""
import os,sys
from protocol112 import ROOT, p, config, artifact, receipts, FIT, PRIOR, AUTH, load, digest, previous, run_many

ID="v056_shadow115"
FROZEN="b5f548c358eb662ef0028bc59543a1ba08b70d871c821a0a23c57be397306d9f"


def design():
    import shadow115
    assert digest(ROOT/"runs/research"/FIT/"plan.json")==FROZEN
    assert all(digest(ROOT/"runs/research"/n/"plan.json")==h for n,h in PRIOR.items())
    files=shadow115.inputs()+receipts("v056_pair109","verify")+receipts(FIT,"fit","verify")
    files+=[AUTH,"src/test_shadow115.py","src/shadow115.py","src/diagnose115.py"]
    files+=["weights/"+w["source"]+"/"+key+".pt" for key,w in artifact(FIT,"fit").items()]
    plan=previous(ID,files,dict(unit={},pilot={},fit={},evaluate={},verify={}),
          "Historical CPU only. Compare single-step action proposals on all 40 old G6Half trajectories, with no environment transitions.",
          hypothesis="The spatial heads may change command geometry even on a shared recorded state. No post-intervention simulator evidence.",
          criterion="40 old rows across 20 roots and both seeds, retain all 9 measured near events. Reconstruct prior issued commands and repeat summaries. No policy selection.",
          budget_policy=config(),episodes=0,updates=0,gpu_seconds=0,source=FROZEN)
    for t in plan["tasks"]:t["script"]="src/diagnose115.py"
    assert plan["budget"]=={"cpu":5}
    return plan


def execute(stage,plan):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    import torch,shadow115
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_shadow115"]],False)
        return dict(tests=True)
    if stage=="pilot":
        data=artifact("v056_pair109","verify")
        trials=[r for b in data["records"] for r in b["rows"] if r["group"]=="G6Half"]
        assert len(trials)==40 and sum(r["near"]>0 for r in trials)==9
        return dict(n=40,near=9)
    if stage=="fit":return dict(updates=0,episodes=0)
    rows=shadow115.run()
    if stage=="verify":
        assert rows==load(ROOT/"runs/research"/ID/"attempts/evaluate/1/out/result.json")["result"]
    return rows


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
    p.STUDIES[ID]="diagnose115"
    p.main(sys.argv[1:])
