"""Supplement IV-A: read-only goal substitutions on CPU, before any new fit."""
import os
import sys
import json
from protocol96 import (p, ROOT, artifact, receipts, contract, digest, run_many,
                         FIT as BASE, PREV)
from robotdata91 import inputs91

AUDIT="v056_goal105"
THIRD="v056_fit101"
PAIR="v056_pair104"
CORE="v056_core90"
MODELS=("C100","C101","Stable")
TESTS=("Pred","Copy","Roll","Bank","Teacher","Masked","Ref")
SEEDS=(3072,3073)
SOURCES={CORE:"55ca200e9994b0b229e80affda63e401b46e58ee2ed2ba0a522c27836319ca45",
         BASE:"f9c10fc4cde11eeda04007aa719391c945b372cff7f0b42725414faa5739c3af",
         THIRD:"64537f3d70386322e5f9844ecd91705534a2c00675f8e57c600969d6d72ec8ac",
         PAIR:"74ce1b6b8bf1259dd5549765c8fdda3c60fc828fc3314b65d96ac61dd28b7104"}


def sources():
    return {f"{model}_{seed}":THIRD if model=="Stable" else BASE
            for model in MODELS for seed in SEEDS}


def design():
    import contrast105
    for run,checksum in SOURCES.items():
        assert digest(ROOT/"runs/research"/run/"plan.json")==checksum
    assert artifact(PAIR,"verify")["statistics"]["episodes"]==720
    paths=inputs91()+receipts(CORE,"verify")+receipts(PAIR,"verify")+contrast105.inputs()
    for run in (BASE,THIRD):
        paths+=receipts(run,"fit","verify")
    paths+=["src/"+f for f in ("intents105.py","test_intents105.py","contrast105.py","test_contrast105.py",
                               "test_actor97.py","test_robotdata91.py","test_net101.py")]
    paths+=[f"weights/{source}/{name}.pt" for name,source in sources().items()]
    plan=contract(AUDIT,list(map(str,paths)),dict(unit={},pilot={},fit={},evaluate={},verify={}),
        "Can a deployed shared action head use the predicted goal when no goal image is available?",
        hypothesis="The learned target should outperform zero intent and permutation and move the right arm toward an alternative visible goal at fixed reference.",
        criterion="CPU only. Validate six existing weights, recompute all 1140 packet errors to 1e-5 mm; paired +3 scores on 1110 packets per weight, no missing roots or silent omissions, two replays and no retraining.",
        group_sources=sources(),protocol_sha=SOURCES,base_revision="cc8049954d6b88a00549b5bc0a376df20de56915",
        episodes=0,updates=0,gpu_seconds=0,tests=list(TESTS),seeds=list(SEEDS),roots=artifact(PREV,"pilot")["meta"]["dev_seeds"],
        primary="Descriptive only. Average 5-step xyz error at arm-time positions on 10 dev roots. No inferential test or policy selection.",
        horizon="k=3. Use t=0..110. Report active same colour/skill throughout, crossing and idle separately. +3 and masked teacher are diagnostics only.",
        branches="Pred, zero intent, cross-root roll by one, nearest training root same time and assignments with Copy fallback, actual teacher, teacher with tracking removed, fitted reference alone.",
        control="Keep observation, deployed reference and actor fixed. Separate first dispatch colour, position, wait and visual counterfactuals. No projection or execution.")
    for task in plan["tasks"]:
        task["script"]="src/protocol105.py"
    assert plan["budget"]=={"cpu":5}
    return plan


def weights():
    items={}
    for name,source in sources().items():
        ck=ROOT/"weights"/source/(name+".pt")
        assert digest(ck)==artifact(source,"fit")[name]["sha"]
        items[name]=str(ck.relative_to(ROOT))
    return items


def benchmark(tags=None):
    import torch
    import actor97,net101,train97,intents105,contrast105
    torch.set_num_threads(2)
    torch.manual_seed(105)
    (a,b,stats),beta=train97.check_data()
    reference=contrast105.prepare()
    rows={}
    for name,f in weights().items():
        if tags is not None and name not in tags:continue
        source=sources()[name]
        m=(net101 if source==THIRD else actor97).restore(f)
        assert torch.equal(m.beta,beta) and m.name==name.split("_")[0]
        assert all(torch.equal(getattr(m,"norm_"+k),v) for k,v in stats.items())
        row=intents105.evaluate(m,a,b)
        assert abs(row["full_mm"]-artifact(source,"verify")[name]["xyz_mm"])<1e-5
        assert list(row["cells"])==list(TESTS)
        with torch.inference_mode():
            row["contrast"]=contrast105.measure(m,intents105.observation(b),reference)
        rows[name]=row
    json.dumps(rows,allow_nan=False)
    return rows


def execute(stage,plan):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_intents105","test_contrast105","test_net101",
                   "test_robotdata91","test_actor97"]],False)
        return dict(checked=True)
    if stage=="pilot":
        return benchmark(["C100_3072"])
    if stage=="fit":
        return dict(updates=0,episodes=0,paths=weights())
    data=benchmark()
    from pathlib import Path
    def before(node):
        f=Path("runs/research")/AUDIT/"attempts"/node/"1/out/result.json"
        return json.loads(f.read_text())["result"]
    assert data["C100_3072"]==before("pilot")["C100_3072"]
    if stage=="verify":assert data==before("evaluate")
    return data


if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    p.STUDIES[AUDIT]="protocol105"
    p.main(sys.argv[1:])
