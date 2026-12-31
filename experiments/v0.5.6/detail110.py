"""Exploratory CPU replay of the ten development roots. No updates or physics."""
import sys
import os
import json
from protocol107 import (ROOT,p,SEEDS,FIT,DG,BASE,PREV,previous,receipts,config,
                         load,run_many,artifact,digest)

ID="v056_detail110"
SHA="6897a7367d49a5f656fe06b2a7287059538f260e56b9bd893a192f224c02b603"


def design():
    import robotdata91
    assert digest(ROOT/"runs/research"/FIT/"plan.json")==SHA
    files=robotdata91.inputs91()+receipts(FIT,"fit","verify")+receipts(BASE,"fit","verify")
    files+=receipts(PREV,"pilot")+["src/test_explain110.py","src/explain110.py","src/policy107.py"]
    for k,w in artifact(FIT,"fit").items():
        files.append("weights/"+w["source"]+"/"+k+".pt")
    plan=previous(ID,files,dict(unit={},pilot={},fit={},evaluate={},verify={}),
          "Post-hoc study of weak coordinate response after training. Recorded development decisions only.",
          hypothesis="Cross-root goals at fixed task and observation may have little influence even with relation supervision.",
          criterion="10 unfiltered development trajectories, both seeds. Match all prior action errors and repeat paired coordinate diagnostics. No gradient or policy change.",
          scope="Teacher and holding labels for scoring only. Compare deployment across +15-valid, crossing and censored endpoints.",
          budget_policy=config(),episodes=0,updates=0,gpu_seconds=0,source=SHA)
    for t in plan["tasks"]:t["script"]="src/detail110.py"
    assert plan["budget"]=={"cpu":5}
    return plan


def run(tags):
    import train97,torch,policy107,explain110
    torch.set_num_threads(2)
    (_,b,_),_=train97.check_data()
    fitted=artifact(FIT,"fit")
    result={}
    with torch.inference_mode():
        for name,seed in tags:
            k=f"{name}_{seed}"
            r=fitted[k]
            m=policy107.load_actor(dict(policy=name,training=seed,key=k,dir=r["source"],weights=r["sha"]))
            result[k]=explain110.evaluate(m,b)
    json.dumps(result,allow_nan=False)
    return result


def execute(stage,plan):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_explain110"]],False)
        return dict(tests=True)
    if stage=="pilot":return run([("G6",3072)])
    if stage=="fit":return dict(updates=0,episodes=0)
    def prior(step):
        return load(ROOT/"runs/research"/ID/"attempts"/step/"1/out/result.json")["result"]
    rows=run([(g,s) for g in DG for s in SEEDS])
    assert prior("pilot")["G6_3072"]==rows["G6_3072"]
    if stage=="verify":assert rows==prior("evaluate")
    return rows


if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    p.STUDIES[ID]="detail110"
    p.main(sys.argv[1:])
