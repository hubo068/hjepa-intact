"""Read-only CPU follow-up. Check learned conditioning on old offline data only.

Neither the optimizer nor a simulator is called. A component can be sensitive
to its input without increasing held-out episode success.
"""
import os,sys
from protocol96 import ROOT,p,artifact,receipts,digest,load,contract,run_many

ID="v056_branch120"
SOURCE="v056_fit116"
PRIOR="e40c2e9bf5e0ed89dabc3f43f3921c887d83211f9381285ed60c835cf9ab10cb"
GROUPS=("I10","I01","I11")
SEEDS=(3072,3073)


def design():
    import robotdata91 as ds
    assert digest(ROOT/"runs/research"/SOURCE/"plan.json")==PRIOR
    old=artifact(SOURCE,"fit")
    inputs=ds.inputs91()+receipts(SOURCE,"pilot","fit","verify")+receipts("v056_fit92","pilot")
    inputs+=["src/branch120.py","src/test_branch120.py"]
    inputs+=[f"weights/{SOURCE}/{k}.pt" for k in (f"{g}_{s}" for g in GROUPS for s in SEEDS)]
    plan=contract(ID,inputs,dict(unit={},pilot={},fit={},evaluate={},verify={}),
         "Post-training action-conditioning check prompted by an initial zero gradient. CPU only.",
         hypothesis="Forward can learn action dependence from zero-initialized modulation. Swapping within-schedule actions or visual increments across roots may impair the offline objective.",
         criterion="All six final models, first training minibatch gradient before and after, 10 old development roots and every transition exactly once. Repeat the full output. Include zero or negative effects. No significance test.",
         groups=list(GROUPS),training=list(SEEDS),source=PRIOR,episodes=0,updates=0,gpu_seconds=0,
         scope="Keep current observations, model, and history fixed. Cyclic roll by one root at identical packet indices. No optimization, physical actions or closed-loop scores.")
    for t in plan["tasks"]:t["script"]="src/branch120.py"
    assert plan["budget"]=={"cpu":5}
    return plan


def starts():
    # 16 full windows (0..111); last transition 112 with full three-entry context.
    return [(i,0) for i in range(0,112,7)]+[(106,6)]


def exchange(x):
    assert x.ndim==3 and x.shape[:2]==(10,7)
    return x.roll(1,0)


def gradients(m,s):
    import torch,dyn116
    parts=dict(act=m.core.action_encoder,predictor=m.core.predictor,actor=m.core.intent_actor,
               image=m.camera,state=m.observation)
    _,terms=m.objective(s)
    return {k:dyn116._gradients(terms[k],parts) for k in ("local","forward") if k in terms}


def diagnose(m,b):
    import torch,original90,dyn116,net101
    import robotdata91 as ds
    from robot92 import stats92
    rows={}
    def keep(branch,x):
        assert x.shape==(10,7) and torch.isfinite(x).all()
        rows.setdefault(branch,[]).append(x[:,skip:].double())
    for start,skip in starts():
        s=dyn116.sequence(b,[(i,start) for i in range(10)])
        task={k:s[k][:,:7] for k in ds.INPUT}
        z=m.state(s)[:,:8]
        y=s["y"][:,:7]
        core=m.core
        if m.opts["forward"]:
            actions=(y/y.new_tensor(ds.SCALE)).flatten(-2)
            def f(x):
                return original90.forward90(core,z,core.action_encoder(x))
            a=f(actions)
            alt=f(exchange(actions))
            for k,x in (("f_matched",a),("f_swap",alt),("f_copy",z[:,:7])):
                keep(k,(x-z[:,1:]).square().mean(-1))
            keep("f_change",(a-alt).square().mean(-1))
        if m.opts["local"]:
            local=m.local_intent(s,z)
            h=core.action_encoder(task["prev"].flatten(-2))
            target=ds.normalize91(y-m.reference(task),stats92(m))
            w=net101.action_weight(y,task["prev"],m.opts)
            def act(u):
                return core.intent_actor.action_mean(z[:,:7],u,h).reshape_as(y)
            a=act(local)
            alt=act(exchange(local))
            for k,x in (("i_matched",a),("i_swap",alt),("i_zero",act(torch.zeros_like(local)))):
                keep(k,net101.action_error(x,target,w,False))
            delta=((a-alt)*m.norm_std).reshape(10,7,5,2,7)[...,:3]
            keep("i_change",delta.norm(dim=-1).mean((-1,-2))*1000.)
    out={}
    for key,values in rows.items():
        t=torch.cat(values,dim=1)
        assert t.shape==(10,113)
        out[key]=t.mean(1).tolist()
    return out


def compute():
    import torch,dyn116,train97,fit92
    (a,b,_),_=train97.check_data()
    old=artifact(SOURCE,"fit")
    out={}
    for g in GROUPS:
        for seed in SEEDS:
            k=f"{g}_{seed}"
            path=ROOT/"weights"/SOURCE/(k+".pt")
            sha=digest(path)
            assert sha==old[k]["sha"]
            ck=torch.load(path,map_location="cpu",weights_only=True)
            assert ck["name"]==g and ck["seed"]==seed
            m=dyn116.create(g,seed,ck["beta"],ck["stats"]).eval()
            assert fit92.sha(m)==old[k]["init"]
            s=dyn116.sequence(a,fit92.draw(seed)[0])
            first=gradients(m,s)
            m.load_state_dict(ck["model"],strict=True)
            assert fit92.sha(m)==old[k]["after"]
            last=gradients(m,s)
            with torch.inference_mode():data=diagnose(m,b)
            out[k]=dict(start=first,end=last,dev=data,sha=sha,transitions=1130)
    return out


def execute(stage,plan):
    import torch
    torch.set_num_threads(2)
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_branch120"]],False)
        return dict(tests=True)
    if stage=="pilot":
        roots=artifact("v056_fit92","pilot")["meta"]["dev_seeds"]
        assert len(set(roots))==10
        return dict(roots=roots)
    if stage=="fit":return dict(updates=0,episodes=0)
    rows=compute()
    if stage=="verify":
        assert rows==load(ROOT/"runs/research"/ID/"attempts/evaluate/1/out/result.json")["result"]
    return rows


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
    p.STUDIES[ID]="branch120"
    p.main(sys.argv[1:])
