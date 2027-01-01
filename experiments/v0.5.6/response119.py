"""CPU diagnostic on the old development tapes. No fitting and no state transitions."""
import os,sys
from protocol96 import ROOT, p, artifact, receipts, digest, load, contract, run_many

ID="v056_response119"
SOURCE="v056_fit112"
PRIOR="b5f548c358eb662ef0028bc59543a1ba08b70d871c821a0a23c57be397306d9f"
GROUPS=("C101","G6","T12","R12")
SEEDS=(3072,3073)
EPS=.006


def design():
    import robotdata91 as ds
    assert digest(ROOT/"runs/research"/SOURCE/"plan.json")==PRIOR
    old=artifact(SOURCE,"fit")
    inputs=ds.inputs91()+receipts(SOURCE,"fit","verify")+["src/response119.py","src/test_response119.py"]
    inputs+=[f"weights/{old[k]['source']}/{k}.pt" for k in (f"{g}_{s}" for g in GROUPS for s in SEEDS)]
    plan=contract(ID,inputs,dict(unit={},pilot={},fit={},evaluate={},verify={}),
         "Measure direct sensor-to-endpoint sensitivity. No training, blind inputs or simulation.",
         hypothesis="The added sensor path can attenuate or amplify a 6 mm input error. Pinned and free heads agree on the original inputs.",
         criterion="10 full development roots, four verified checkpoints per seed, two seeds, all assigned arms and axes. Replay both signs, validate the unperturbed error, and reproduce every row. Descriptive only.",
         groups=list(GROUPS),training=list(SEEDS),epsilon=EPS,source=PRIOR,episodes=0,updates=0,gpu_seconds=0,
         scope="Only the final measured sample and its corresponding tracking channel are shifted. Previous issued instructions, goals, time tokens and views unchanged. Projector off. No score or checkpoint choice.")
    for t in plan["tasks"]:t["script"]="src/response119.py"
    assert plan["budget"]=={"cpu":5}
    return plan


def shift(x,arm,axis,sign):
    from sensor65 import DELTA,SCALE
    assert arm in (0,1) and axis in (0,1,2) and sign in (-1,1)
    idx=7*arm+axis
    tr=x["robot"].clone()
    tr[:,-1,idx]+=sign*EPS/SCALE[axis]
    tr[:,-1,14+idx]+=sign*EPS/DELTA[axis]
    return dict(x,robot=tr)


def sample(model,group,x,arm,axis,nominal):
    """Pin only the trained correction at its value before perturbation."""
    import torch
    import policy112 as p112
    pinned=group in ("T12","R12")
    if pinned:
        h=model.correction(x["ids"],x["skills"],x["goals"],p112.center(x))*model.norm_std
        torch.testing.assert_close(nominal,model.reference(x)+p112.old_residual(model.prior,x)+h,atol=1.e-6,rtol=0.)
    values=[]
    for sign in (-1,1):
        v=shift(x,arm,axis,sign)
        y,ref,_=model.predict_packet(v)
        frozen=ref+p112.old_residual(model.prior,v)+h if pinned else y
        values.append(torch.stack([y,frozen,ref],dim=-1)[:,-1,arm*7+axis])
    sensitivity=(values[1]-values[0])/(2*EPS)
    assert torch.isfinite(sensitivity).all()
    expected=.875 if pinned else .75
    torch.testing.assert_close(sensitivity[:,2],torch.full_like(sensitivity[:,2],expected),atol=1.e-5,rtol=0.)
    return sensitivity


def diagnostics():
    import torch
    import policy112 as old
    import fit112,train97
    (_,b,_),_=train97.check_data()
    x=fit112.flattened(b)
    prior=artifact(SOURCE,"fit")
    prior_dev=artifact(SOURCE,"verify")
    seeds=artifact("v056_fit92","pilot")["meta"]["dev_seeds"]
    out={}
    with torch.inference_mode():
        for s in SEEDS:
            for g in GROUPS:
                k=old.key(g,s)
                r=prior[k]
                m=old.load_actor(dict(policy=g,training=s,dir=r["source"],key=k,weights=r["sha"]))
                y=m.predict_packet(x)[0]
                err=(y-b["y"].flatten(0,1)).reshape(10,114,5,2,7)
                pos=err[...,:3].norm(dim=-1).mean()*1000
                assert abs(float(pos)-prior_dev[k]["pred"]["mm"])<1.e-4
                cells=[]
                for arm in range(2):
                    valid=x["ids"][:,arm]>0
                    for axis in range(3):
                        v=sample(m,g,x,arm,axis,y)
                        for i,root in enumerate(seeds):
                            z=v.reshape(10,114,3)[i][valid.reshape(10,114)[i]].double()
                            assert len(z)>0
                            cells.append(dict(root=root,arm=arm,axis=axis,count=len(z),
                                    absolute=z.abs().sum(0).tolist(),signed=z.sum(0).tolist(),
                                    amplified=(z.abs()>1).sum(0).tolist()))
                out[k]=dict(sha=r["sha"],mm=float(pos),cells=cells)
    return out


def execute(stage,plan):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    import torch
    torch.set_num_threads(2)
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_response119"]],False)
        return dict(tests=True)
    if stage=="pilot":
        roots=artifact("v056_fit92","pilot")["meta"]["dev_seeds"]
        assert len(set(roots))==10
        return dict(roots=roots)
    if stage=="fit":return dict(updates=0,episodes=0)
    rows=diagnostics()
    if stage=="verify":
        assert rows==load(ROOT/"runs/research"/ID/"attempts/evaluate/1/out/result.json")["result"]
    return rows


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
    p.STUDIES[ID]="response119"
    p.main(sys.argv[1:])
