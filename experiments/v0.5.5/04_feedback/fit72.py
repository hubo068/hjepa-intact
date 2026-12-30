"""Identical samples and optimizer budgets. Separate initialization and gradient probes."""
from pathlib import Path
import hashlib,sys
import numpy as np
import torch
import dataset69 as ds
from design65 import PROJECT,read,TAGS
from train69 import build_prior
from fit65 import evaluate,scores
from baseline62 import save,digest
from pilot68 import initialization
from policy72 import Feedback,LOSSES

def samples(extra):
    ordinary=ds.load(TAGS[:7],False)
    both=ds.join(ordinary,ds.load(TAGS[:7],True))
    if extra:
        import collect73
        more=collect73.load(TAGS[:7])
        np.testing.assert_array_equal(more["seed"],ordinary["seed"])
        assert more["teach"].any()
        both={k:np.concatenate((both[k],more[k])) for k in both}
    return both,build_prior(ordinary)


def gradients(m):
    modules=dict(actor=m.bc if m.group=="BC" else m.control.actor,vision=m.vision,
                 fusion=m.fuse,action_encoder=m.control.action_encoder,goal=m.intent,
                 forward=m.control.forward_model if hasattr(m.control,"forward_model") else None,
                 inverse=getattr(m,"inverse",None),objects=m.outcome)
    def norm(seq):
        vals=[p.grad.detach().float().abs().sum() for p in seq if p.grad is not None]
        return float(sum(vals))
    values={k:norm(block.parameters()) for k,block in modules.items() if block is not None}
    values["forward"]=norm([p for n,p in m.control.named_parameters()
                      if not n.startswith(("action_encoder.","actor."))])
    for k in ["actor","vision","fusion","action_encoder","goal"]: assert values[k]>0,k
    assert [int(values.get(k,0)>0) for k in ("forward","objects","inverse")]==list(map(int,LOSSES[m.method])),values
    return values


def optimize(net,data,draws,seed):
    opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(draws),eta_min=.000012)
    torch.manual_seed(seed+100)
    log=[]
    for i,ix in enumerate(torch.as_tensor(draws,device="cuda"),1):
        b={k:v[ix] for k,v in data.items()}
        b["prev"]+=.008*torch.randn_like(b["prev"])
        b["robot"]+=.015*torch.randn_like(b["robot"])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,terms=net.objective(b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if i in (1,450,900):
            log.append(dict(step=i,loss=loss.item(),terms={k:v.item() for k,v in terms.items()},
                            gradients=gradients(net)))
        opt.step()
        sch.step()
    return log


def train(label,items,extra):
    data,prior=samples(extra)
    valid=ds.load(["dev"],False)
    assert not set(data["seed"]) & set(valid["seed"])
    out=PROJECT/"runs"/label
    weights=PROJECT/"weights"/label
    tr,val=ds.tensors(data),ds.tensors(valid)
    for key,variant,method,seed in items:
        path=weights/(key+".pt")
        rec=out/(key+".json")
        if rec.exists():
            old=read(rec)
            assert old["sha"]==digest(path) and old["spec"]==[variant,method,seed]
            continue
        torch.manual_seed(seed)
        net=Feedback(variant,method)
        net.beta.copy_(torch.from_numpy(prior))
        init=initialization(net)
        draws,fingerprint=ds.indices(data,seed)
        assert draws.shape==(900,192)
        log=optimize(net.cuda(),tr,draws,seed)
        with path.open("xb") as f:torch.save(net.state_dict(),f)
        del net
        model=Feedback(variant,method)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        metric=scores(valid,evaluate(model.cuda(),val,valid))
        save(rec,dict(spec=[variant,method,seed],init=init,draw=fingerprint,log=log,
             sha=digest(path),offline=metric,counts=ds.report(data),
             repeat_samples=int((draws[:,:128]>=140*114).sum()),peak_mb=torch.cuda.max_memory_allocated()/1.e6))
        print(key,variant,metric["xyz_mm"],flush=True)
        del model


if __name__=="__main__":
    label,rank=sys.argv[1:]
    items=read(PROJECT/"runs"/label/"models.json")
    train(label,items[int(rank)::4],label!="v055i_pilot")
