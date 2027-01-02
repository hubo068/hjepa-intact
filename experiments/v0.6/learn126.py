"""Budgeted fitting nodes for the two V0.6 arms of the study."""
import os,sys
from protocol121 import (active,MT,HIGH,ROOT,FIT,config,contract,SEEDS,receipts,artifact,load,digest,run_many,bounded)

def design():
    run=active()
    if run==MT:
        import mt128
        info=mt128.freeze()
        files=info["inputs"]
        objective="Compare independent, shared dynamics and shared or adapted actors on three recorded tasks."
        criterion=info["primary"]+" Full coverage and checkpoint replay twice. Separate old-task drift."
        updates=info["updates"]
    else:
        assert run==HIGH
        import plan127 as h
        files=receipts(FIT,"fit","verify")+["src/plan127.py","src/test_plan127.py"]
        for seed in SEEDS:
            files+=list(h.inputs(seed))
            for g in ("BC","I11"):
                k=f"{g}_{seed}"
                assert digest(ROOT/"weights"/FIT/(k+".pt"))==artifact(FIT,"fit")[k]["sha"]
        objective="Does a two-stage conditional prediction change short-term goals and frozen actions?"
        criterion="All retained fits, two-seed held-out checks with goal and action interventions. Online A-D tests separate."
        updates=h.UPDATES*2
        info=dict(seeds=list(SEEDS),groups=["H0","HJ","NoAction"],batch=h.BATCH,steps=h.STEPS,actors=["BC","I11"])
    return contract(run,[str(f) for f in files],dict(unit={},pilot={},fit=dict(gpu_seconds=config()["allocation"][run],updates=updates),
        evaluate={},verify={}),objective,hypothesis=objective,criterion=criterion,study=info)

def execute(stage,plan):
    import torch
    torch.set_num_threads(4 if active()==MT else 2)
    run=active()
    out=ROOT/"weights"/run
    d=ROOT/"runs"/run
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_mt128" if run==MT else "test_plan127"]],False)
        return dict(tests=True)
    if run==MT:import mt128 as m
    else:import plan127 as h
    if stage=="pilot":
        if run==MT:
            info=m.freeze()
            assert info==plan["campaign"]["study"]
            return dict(roots=info["roots"],count=info["jobs"])
        return dict(check=h.pilot(SEEDS[0]))
    if stage=="fit":
        d.mkdir()
        out.mkdir()
        ranks=range(1 if run==MT else 2)
        bounded([[sys.executable,"-B","-u","src/learn126.py",str(i)] for i in ranks])
        return {str(i):load(d/f"fit_{i}.json") for i in ranks}
    assert stage in ("evaluate","verify")
    v=m.verify(out) if run==MT else {str(s):h.verify(out/f"plan_{s}.pt") for s in SEEDS}
    from science_runner import save
    import json
    v=json.loads(json.dumps(v,allow_nan=False))
    if stage=="evaluate":save(d/"audit.json",v)
    else:assert v==load(d/"audit.json")
    return v

if __name__=="__main__":
    import torch
    from science_runner import save
    rank=int(sys.argv[1])
    assert os.environ["HJ_TASK_ID"]=="fit" and os.environ["CUDA_VISIBLE_DEVICES"]==str(rank)
    run=active()
    out=ROOT/"weights"/run
    device=torch.device("cuda:0")
    assert torch.cuda.device_count()==1
    if run==MT:
        import mt128
        assert rank==0
        x=mt128.fit(out,device)
    else:
        import plan127
        assert run==HIGH and rank in (0,1)
        s=SEEDS[rank]
        x=plan127.fit(s,device,out/f"plan_{s}.pt")
    save(ROOT/"runs"/run/f"fit_{rank}.json",x)
