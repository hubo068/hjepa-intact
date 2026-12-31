"""Deployment-only input to a small H0 interface probe. No ground-truth tokens."""
import torch
from torch.nn.functional import one_hot
from robotdata91 import INPUT,SCALE


def fields(x):
    assert set(x)==set(INPUT)
    ids=x["ids"].long()
    busy=ids>0
    b=len(ids)
    assert ids.shape==(b,2) and x["views"].shape==(b,3,384)
    colors=((ids-1)//54).clamp_min(0)
    onehot=one_hot(colors,3)*busy[...,None]
    u=x["goals"].new_zeros(b,64).float()
    u[:,:10]=one_hot(x["skills"].long(),5).flatten(1)
    u[:,10:16]=onehot.flatten(1)
    u[:,16:18]=busy
    # Only dispatch coordinates and arm states are in this cache. No invented
    # object crops. Pool each global DINO token to a fixed descriptor for wiring.
    tokens=u.new_zeros(b,9,256)
    valid=busy.new_zeros(b,9)
    valid[:,6:]=True
    tokens[:,6:,:128]=x["views"][:,[1,2,0]].float().reshape(b,3,128,3).mean(-1)
    tokens[:,6:,240]=1.
    tokens[:,6:,241]=1.
    tokens[:,6:9,166:169]=torch.eye(3,device=u.device)
    robot=x["robot"].float()
    scale=u.new_tensor(SCALE).reshape(2,7)
    hands=robot[:,-1,:14].reshape(b,2,7)*scale
    tokens[:,6:8,128:135]=hands
    tokens[:,6:8,135:142]=(robot[:,-1,:14]-robot[:,-2,:14]).reshape(b,2,7)*scale
    tokens[:,6:8,142:149]=x["prev"][:,-1].reshape(b,2,7)*scale
    tokens[:,6:8,149:156]=robot[:,-1,14:].reshape(b,2,7)*scale
    desired=u.new_zeros(b,256)
    for a in (0,1):
        k=torch.where(busy[:,a])[0]
        goal=x["goals"][k,a].float()
        loc=goal.reshape(-1,2,2)
        rel=loc-hands[k,a,None,:2]
        j=colors[k,a]
        for kind in (0,1):
            obj=j+kind*3
            assert not valid[k,obj].any()
            valid[k,obj]=True
            tokens[k,obj,128:130]=loc[:,kind]
            tokens[k,obj,160:163]=onehot[k,a].float()
            tokens[k,obj,163+kind]=1.
            tokens[k,obj,192:194]=rel[:,kind]
            tokens[k,obj,194:196]=loc[:,1]-loc[:,0]
            tokens[k,obj,196+a]=1.
            tokens[k,obj,240]=1.  # assignment present; image/track confidence unknown
        w=a*16
        desired[k,w:w+4]=goal
        desired[k,w+4:w+8]=rel.flatten(1)
        desired[k,w+8:w+11]=onehot[k,a].float()
        desired[k,w+11]=1.  # desired On relation
    context=u.new_zeros(b,3,32)
    context[:,:,:3]=torch.eye(3,device=u.device)
    context[:,:,3]=u.new_tensor([5/30,15/30,0.])
    context[:,:,4]=u.new_tensor([1.,1.,0.])
    context[:,:,5]=1.  # simulated domain
    context[:,:,6]=1/30
    slots=busy.any(-1,keepdim=True).expand(-1,3)
    return u,tokens,valid,desired,context,slots


def probe():
    """One backward pass, no optimizer, no rollout, no selection."""
    import adapter106 as a
    import train97,actor97
    from fit92 import sha
    torch.manual_seed(106)
    torch.set_num_threads(2)
    (train,_,_),_=train97.check_data()
    model=actor97.restore("weights/v056_fit97/C101_3072.pt").requires_grad_(False).eval()
    before=sha(model)
    obs={k:train[k][:4,0] for k in INPUT}
    z=model.state(obs)
    u,obj,mask,goal,b,slots=fields(obs)
    assert mask.sum(1).tolist()==[5]*4
    h0=a.H0().eval()
    adapter=a.GoalAdapter().eval()
    args=z,u,obj,mask,goal,b,slots
    g=h0(*args)
    y=adapter(z,u,g,slot=1)
    assert y.valid.all()
    torch.testing.assert_close(y.intent,y.z_star-z)
    hist=model.core.action_encoder(obs["prev"].flatten(-2)[:,None])[:,0]
    actor=model.core.intent_actor
    target=actor97.ds.normalize91(train["y"][:4,0]-model.reference(obs),actor97.stats92(model))
    future=model.state({k:train[k][:4,3] for k in INPUT})
    loss,_=a.adapter_loss(y,z,future,y.valid,actor=actor,prev=hist,action=target,
                           latent=0.,direction=0.,relation=0.,execute=1.)
    loss.backward()
    def norm(module):
        return float(sum(p.grad.square().sum() for p in module.parameters() if p.grad is not None).sqrt())
    def action(goals):
        return actor.action_mean(z,adapter(z,u,goals,slot=1).intent,hist)
    with torch.no_grad():
        # Keep state, skill, previous commands and span fixed, exchange the
        # relation outputs only; this is a wiring test for the planner socket.
        perm=a.Goals(g.g.roll(1,0),g.confidence,g.b,g.valid)
        change=float((action(g)-action(perm)).abs().mean())
    assert change>0 and norm(h0)>0 and norm(adapter)>0
    assert sha(model)==before and all(v.grad is None for v in model.parameters())
    return dict(rows=len(z),actor_frozen=True,unchanged=before,h0_gradient=norm(h0),
        adapter_gradient=norm(adapter),normalized_change=change,updates=0,
        params=sum(p.numel() for module in (h0,adapter) for p in module.parameters()))
