"""Deployment for IV-A follow-up. A frozen actor and a single predicted 15-step target."""
import torch
import torch.nn.functional as F
import actor97
import robotdata91 as ds
from goal107 import Goal107,GROUPS
from design65 import PROJECT
from schedule68 import checkpt
from baseline62 import digest

BASE="v056_fit97"
FIT="v056_fit107"
RATIO={"G6Half":.5,"G6Zero":0.}


def key(name,seed):
    return ("G6" if name in RATIO else name)+"_"+str(seed)


def origin(x):
    prev=x["prev"][:,-1].float()
    tcp=x["robot"][:,-1,:14].float()
    assert prev.shape==tcp.shape and prev.shape[-1]==14
    select=prev.new_tensor([1,1,1,0,0,0,0]*2,dtype=torch.bool)
    return torch.where(select,tcp,prev)[:,None]*prev.new_tensor(ds.SCALE)


def attenuate(x,ref,name):
    if name not in RATIO:return ref
    base=origin(x).expand_as(ref)
    return base if name=="G6Zero" else .5*(base+ref)


class Deploy(Goal107):
    absolute=False

    @property
    def norm_absolute_mean(self):return self.base.norm_absolute_mean

    @property
    def norm_absolute_std(self):return self.base.norm_absolute_std

    def reference(self,x):
        if self.name=="G6Zero":return origin(x).expand(-1,5,-1)
        return attenuate(x,self.base.reference(x),self.name)


def basepath(seed):
    return PROJECT/"weights"/BASE/(key("C101",seed)+".pt")


def load_actor(j):
    name,seed=j["policy"],j["training"]
    assert name in ("C101",*GROUPS,*RATIO) and seed in (3072,3073)
    assert j["key"]==key(name,seed) and j["dir"]==(BASE if name=="C101" else FIT)
    path=checkpt(j)
    assert j["weights"]==digest(path)
    base=actor97.restore(basepath(seed)).requires_grad_(False).eval()
    assert base.name=="C101"
    if name=="C101":
        assert path==basepath(seed)
        return base
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["source"]==digest(basepath(seed)) and ck["seed"]==seed
    assert ck["name"]==("G6" if name in RATIO else name)
    model=Deploy(base,ck["name"])
    for unit in ("h0","adapter","relation"):getattr(model,unit).load_state_dict(ck[unit],strict=True)
    model.name=name
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def step(m,x,cache,mode):
    assert set(x)==set(ds.INPUT) and cache is None and mode=="one"
    y,ref,mu=m.predict_packet(x)
    return y,ref,None,F.pad(mu[:,None],(0,0,0,4)),0
