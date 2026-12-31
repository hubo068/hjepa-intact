"""IV-A2. Follow-up to the first-packet test. CPU, no execution, no optimizer."""
import os
import sys
import json
import protocol105 as prior
from protocol105 import p,ROOT,AUDIT,sources,receipts,contract,weights,run_many,artifact,inputs91,digest

ID="v056_sweep106"
PLAN="090e4872526248aa623b379c5ed3580c1aa03a9e3549660cec248b786cee3e6e"


def design():
    assert digest(ROOT/"runs/research"/AUDIT/"plan.json")==PLAN
    cfg=prior.design()
    paths=cfg["inputs"]+receipts(AUDIT,"verify")+["src/"+k for k in
          ("adapter106.py","test_adapter106.py","sweep106.py","test_sweep106.py","tokens106.py")]
    plan=contract(ID,paths,dict(unit={},pilot={},fit={},evaluate={},verify={}),
        "Stage-conditioned coordinate sensitivity on the ten fixed development trajectories",
        hypothesis="First-packet low spatial sensitivity might not extend to active transport or release.",
        criterion="No checkpoint fitting. Compare identical inputs, both signs per valid 10mm axis, report exclusions, separate network and reference. Duplicate CPU replay must agree.",
        roots=cfg["campaign"]["roots"],group_sources=sources(),source=PLAN,
        base_revision="cc8049954d6b88a00549b5bc0a376df20de56915",episodes=0,updates=0,gpu_seconds=0,
        primary="Exploratory after goal105. XYZ displacement, signed displacement along shifted axis and fraction positive at fifth step. Not physical performance.")
    for task in plan["tasks"]:
        task["script"]="src/protocol106.py"
    assert plan["budget"]=={"cpu":5}
    return plan


def measure():
    import actor97,net101,train97,intents105,sweep106,torch
    torch.set_num_threads(2)
    (_,b,_),_=train97.check_data()
    dev=intents105.observation(b)
    observations={}
    with torch.inference_mode():
        for k,f in weights().items():
            m=(net101 if k.startswith("Stable") else actor97).restore(f)
            r=sweep106.evaluate(m,dev)
            assert r["counts"]["active"]==int((dev["ids"]>0).sum())
            observations[k]=r
    json.dumps(observations,allow_nan=False)
    return observations


def execute(stage,plan):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_sweep106","test_adapter106"]],False)
        return dict(tests=True)
    if stage=="pilot":
        from tokens106 import probe
        return probe()
    if stage=="fit":
        return dict(episodes=0,updates=0,weights=weights())
    data=measure()
    if stage=="verify":
        src=ROOT/"runs/research"/ID/"attempts/evaluate/1/out/result.json"
        assert data==json.loads(src.read_text())["result"]
    return data


if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    p.STUDIES.update({AUDIT:"protocol105",ID:"protocol106"})
    p.main(sys.argv[1:])
