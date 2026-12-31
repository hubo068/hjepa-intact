"""Physical G6 residual + a shared, learned local feedback head on both arms.

The old action is re-standardized before adding the new prediction. In
particular, changing the output standard deviation alone cannot move the
untrained policy. No old fitted trajectory is computed in the zero arms.
"""
import torch
from torch import nn
from torch.nn import functional as F
import policy107 as old
from policy107 import ds,origin,digest,checkpt,PROJECT,step,basepath
from stats114 import DEVGROUPS,REFERENCE

FIT="v056_fit112"
NEW=DEVGROUPS[4:]


def key(name,seed):
    return old.key(name,seed)


def teacher(s,sha):
    return old.load_actor(dict(policy="G6",training=s,dir=old.FIT,key=key("G6",s),weights=sha))


def center(x):
    return origin(x).reshape(-1,2,7)


def reference(x,alpha,beta):
    assert alpha in (0.,.125,.25)
    if alpha==0.:return origin(x).expand(-1,5,-1)
    val=ds.hand25(x,beta)
    return val if alpha==.25 else (origin(x)+val)*.5


def old_residual(m,x):
    # Deliberately do not call predict_packet or reference on the old policy.
    z=m.state(x)
    mu=m._mean_action(z,m.target(z,x)-z,x)
    return mu.reshape(-1,5,14)*m.norm_std+m.norm_mean


class Spatial(nn.Module):
    """Same parameter count, linear local controller conditioned on the common task clock.

    Per axis, learn a bias and self feedback. XY additionally receives
    the two object coordinates. XYZ can respond to the other hand.
    """
    def __init__(self):
        super().__init__()
        self.phase=nn.Embedding(163,48)
        self.net=nn.Sequential(nn.Linear(55,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                               nn.Linear(96,5*21))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,ids,skills,goals,hand,relative):
        n=len(ids)
        arms=torch.eye(2,device=ids.device).expand(n,2,2)
        # Equality rather than F.one_hot to avoid an implicit CUDA sync.
        skill=skills[...,None]==torch.arange(5,device=ids.device)
        z=torch.cat((self.phase(ids.long()),arms,skill.float()),-1)
        coef=self.net(z).reshape(n,2,5,21)
        b,h,g1,g2,side=coef.split((7,7,2,2,3),-1)
        units=hand.new_tensor([.06,.10,.08,.5,.5,.5,.4])
        self_term=h*(hand/units)[:,:,None]
        # Same coordinates, same scaling and same active mask in both arms.
        # Only the origin changes from world to current measured TCP.
        xy=goals.reshape(n,2,2,2)
        if relative:xy=xy-hand[:,:,None,:2]
        xy=xy*(ids>0)[...,None,None]/.05
        xy=g1*xy[:,:,0,None]+g2*xy[:,:,1,None]
        sep=(hand[:,:,:3]-hand.flip(1)[:,:,:3])/.25
        joint=side*sep[:,:,None]
        value=b+self_term+F.pad(xy,(0,5))+F.pad(joint,(0,4))
        return value.transpose(1,2).reshape(n,5,14)


class Relative(nn.Module):
    absolute=False

    def __init__(self,name,prior,stats):
        super().__init__()
        assert name in NEW and prior.name=="G6"
        self.prior=prior.eval().requires_grad_(False)
        self.name=name
        self.head=Spatial()
        self.register_buffer("norm_mean",stats["mean"].clone())
        self.register_buffer("norm_std",stats["std"].clone())
        assert self.norm_std.shape==self.norm_mean.shape==(14,) and (self.norm_std>0).all()

    @property
    def base(self):return self.prior.base
    @property
    def norm_absolute_mean(self):return self.base.norm_absolute_mean
    @property
    def norm_absolute_std(self):return self.base.norm_absolute_std

    def train(self,mode=True):
        super().train(mode)
        self.prior.eval()
        return self

    def state(self,x):return self.prior.state(x)
    def target(self,z,x):return self.prior.target(z,x)

    def reference(self,x):
        return reference(x,REFERENCE[self.name],self.base.beta)

    def correction(self,ids,skills,goals,hand):
        return self.head(ids,skills,goals,hand,self.name.startswith(("R","D")))

    def predict_packet(self,x):
        if set(x)!=set(ds.INPUT):raise ValueError("unexpected information in online packet")
        ref=self.reference(x)
        fixed=old_residual(self.prior,x)
        delta=self.correction(x["ids"],x["skills"],x["goals"],center(x))
        total=(fixed-self.norm_mean)/self.norm_std+delta
        return ref+(total*self.norm_std+self.norm_mean),ref,total.flatten(1)


def load_actor(j):
    g,s=j["policy"],j["training"]
    if g not in NEW:return old.load_actor(j)
    assert j["dir"]==FIT and j["key"]==key(g,s)
    path=checkpt(j)
    assert digest(path)==j["weights"]
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["name"]==g and ck["seed"]==s and ck["alpha"]==REFERENCE[g]
    assert digest(basepath(s))==ck["base_sha"]
    m=Relative(g,teacher(s,ck["prior_sha"]),ck["stats"])
    m.head.load_state_dict(ck["head"],strict=True)
    return m.eval().requires_grad_(False)
