"""Fixed-weight CPU diagnostics. Never sent to a simulator. Teacher is offline only."""
import torch
import robotdata91 as ds
from robot92 import stats92


def observation(d):
    return {k:d[k] for k in ds.INPUT}


def masks(x,teach):
    # All views are scored. Separate the arm-time subsets without treating
    # individual packets as independent trials. Crossing includes idle breaks.
    ids=x["ids"]
    skill=x["skills"]
    length=ids.size(1)-3
    same=ids[:,:length]>0
    for j in (1,2,3):
        same=same & (skill[:,j:j+length]==skill[:,:length])
        same=same & (ids[:,j:j+length]>0)
        same=same & (((ids[:,j:j+length]-1)//54)==((ids[:,:length]-1)//54))
    busy=ids[:,:length]>0
    taught=teach[:,:length].bool()
    return {"all":torch.ones_like(busy),"same":same,"cross":busy&~same,
            "idle":~busy,"same_taught":same&taught,"same_other":same&~taught}


def nearest(z,ids,za,ia):
    """G2 uses the training library only. Same packet index and arm assignments."""
    compatible=(ids[:,:,None]==ia.transpose(0,1)[None]).all(-1)
    distance=(z.unsqueeze(2)-za.transpose(0,1)).square().mean(-1)
    best=distance.masked_fill(~compatible,float("inf")).argmin(2)
    return best,compatible.any(2)


def command(m,z,h,g,base):
    mu=m.core.intent_actor.action_mean(z,g-z,h)
    return base+ds.decode91(mu.reshape(-1,5,14),stats92(m))


def averages(residual,change,mask):
    def metric(v):
        pos=v[...,:3].norm(dim=-1)*1000.
        return [pos.mean(-1),pos[...,4],v[...,4,6].abs()]
    columns=torch.stack(metric(residual)+metric(change),-1).double()
    count=mask.sum((1,2))
    sums=(columns*mask[...,None]).sum((1,2))
    return {"n":int(count.sum()),"by_root":torch.cat([count[:,None],sums],1).tolist(),
            "mean":(sums.sum(0)/count.sum()).tolist() if count.sum() else None}


@torch.inference_mode()
def evaluate(m,train,dev):
    # Predict before constructing any teacher or label. Fixed model in eval mode.
    assert not m.training
    x=observation(dev)
    n,q=x["ids"].shape[:2]
    assert (n,q)==(10,114)
    flat={k:v.flatten(0,1) for k,v in x.items()}
    issued,ref,_=m.predict_packet(flat)
    assert issued.shape==(1140,5,14)
    z=m.state(flat)
    p=m.target(z,flat)
    h=m.core.action_encoder(flat["prev"].flatten(-2)[:,None])[:,0]
    assert torch.equal(command(m,z,h,p,ref),issued)
    assert torch.allclose(ref,dev["ref"].flatten(0,1),atol=1e-6,rtol=0)
    e=(issued-dev["y"].flatten(0,1)).reshape(n,q,5,2,7)
    full=e[...,:3].norm(dim=-1).mul(1000).mean()
    short=lambda v:v.unflatten(0,(n,q))[:,:-3].flatten(0,1)
    state=z.reshape(n,q,192)
    true=state[:,3:].flatten(0,1)
    current,goal,prior,base=map(short,(z,p,h,ref))
    assert current.shape==(1110,192)
    # +3, not far_views (+4); no wrap or padding at the end of a trajectory.
    xa=observation(train)
    za=m.state(xa)
    assert za.shape==(34,q,192)
    best,valid=nearest(state[:,:-3],x["ids"][:,:-3],za[:,:-3],xa["ids"][:,:-3])
    bank=za[best,torch.arange(3,q)]
    retrieved=torch.where(valid[...,None],bank,state[:,:-3]).flatten(0,1)
    # Only replace the teacher's tracking error, never the current state.
    teacher_x={k:v[:,3:].flatten(0,1) for k,v in x.items()}
    rob=teacher_x["robot"].clone()
    rob[...,14:]=0
    no_error=m.state(dict(teacher_x,robot=rob))
    targets={"Pred":goal,"Copy":current,"Roll":p.reshape(n,q,192).roll(1,0)[:,:-3].flatten(0,1),
             "Bank":retrieved,"Teacher":true,"Masked":no_error,"Ref":None}
    def arms(v):
        return v.reshape(n,q-3,5,2,7).transpose(2,3)
    groups=masks(x,dev["teach"])
    result={}
    for name,g in targets.items():
        y=base if g is None else command(m,current,prior,g,base)
        assert torch.isfinite(y).all()
        diff=arms(y-dev["y"][:,:-3].flatten(0,1))
        shift=arms(y-short(issued))
        values={k:averages(diff,shift,mask) for k,mask in groups.items()}
        if g is not None:
            values["state_rmse"]=float((g-true).square().mean().sqrt())
            values["intent_rms"]=float((g-current).square().mean().sqrt())
            values["direction"]=float(torch.nn.functional.cosine_similarity(g-current,true-current).mean())
        result[name]=values
    return dict(full_mm=float(full),library_available=int(valid.sum()),cells=result)
