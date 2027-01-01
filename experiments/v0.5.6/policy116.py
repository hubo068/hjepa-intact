"""VII. Fixed-deployment baselines, learned phase substitution and from-scratch mechanisms."""
import torch
from torch import nn
import torch.nn.functional as F

import policy112 as old
import spatial116
import dyn116
from stats118 import SEEDS,REFERENCE
from policy112 import ds,basepath,digest,checkpt,key,step,teacher

FIT="v056_fit116"
OLD=("C101","G6","T12","R12")


class Phase(nn.Module):
    """Infer within-assignment phase from sensor and issued history. No step counter."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5*(28+14)+8+4,256),nn.LayerNorm(256),nn.GELU(),
                               nn.Linear(256,192),nn.GELU(),nn.Linear(192,59))

    @staticmethod
    def assignment(ids):
        # Only the identity of the current dispatch, including 'no job'.
        return (ids.long()+53)//54

    def forward(self,x):
        a=self.assignment(x["ids"])
        n=len(a)
        parts=(x["robot"].float().reshape(n,-1),x["prev"].float().reshape(n,-1),
               x["goals"].float().reshape(n,-1)*10.)
        code=(a[...,None]==torch.arange(4,device=a.device)).float()
        v=torch.cat(parts,-1)[:,None,:].expand(n,2,-1)
        return self.net(torch.cat((v,code),-1))

    def estimate(self,x):
        pred=self(x)
        a=self.assignment(x["ids"])
        ids=(a-1)*54+1+pred[...,:54].argmax(-1)
        units=pred[...,54:].argmax(-1)
        return dict(x,ids=ids.masked_fill(a==0,0),skills=units.masked_fill(a==0,0))

    def objective(self,x):
        active=x["ids"]>0
        z=self(x)
        def avg(v,k):
            losses=F.cross_entropy(v.flatten(0,1),k.flatten().long(),reduction="none")
            return (losses*active.flatten()).sum()/active.sum().clamp_min(1)
        packet=avg(z[...,:54],(x["ids"]-1)%54)
        skill=avg(z[...,54:],x["skills"])
        return packet+skill,dict(packet=packet,skill=skill)


class LearnedPhase(nn.Module):
    name="Clock"
    absolute=False

    def __init__(self,zero,clock):
        super().__init__()
        assert zero.name=="Zero"
        self.zero=zero
        self.clock=clock

    @property
    def base(self):return self.zero.base
    @property
    def norm_mean(self):return self.zero.norm_mean
    @property
    def norm_std(self):return self.zero.norm_std
    @property
    def norm_absolute_mean(self):return self.zero.norm_absolute_mean
    @property
    def norm_absolute_std(self):return self.zero.norm_absolute_std

    def predict_packet(self,x):
        assert set(x)==set(ds.INPUT)
        self.estimate=self.clock.estimate(x)
        return self.zero.predict_packet(self.estimate)


def load_actor(j):
    g,s=j["policy"],j["training"]
    if g in OLD:return old.load_actor(j)
    assert j["dir"]==FIT and j["key"]==key(g,s) and s in SEEDS
    path=checkpt(j)
    assert digest(path)==j["weights"]
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert (ck["name"],ck["seed"],ck["alpha"])==(g,s,REFERENCE[g])
    if g in dyn116.GROUPS:
        m=dyn116.create(g,s,ck["beta"],ck["stats"])
        m.load_state_dict(ck["model"],strict=True)
    elif g=="Clock":
        zero=load_actor(dict(j,policy="Zero",key=key("Zero",s),weights=ck["zero_sha"]))
        clock=Phase()
        clock.load_state_dict(ck["clock"],strict=True)
        m=LearnedPhase(zero,clock)
    else:
        assert digest(basepath(s))==ck["base_sha"]
        m=spatial116.Relative(g,teacher(s,ck["prior_sha"]),ck["stats"])
        m.head.load_state_dict(ck["head"],strict=True)
    return m.eval().requires_grad_(False)
