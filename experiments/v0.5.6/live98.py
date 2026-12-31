"""One full packet per observation. CPU actor and common GPU perception."""
from unittest.mock import patch
import torch
import original90
import robot92
import actor97
from baseline62 import digest
from schedule68 import checkpt
from design65 import PROJECT


def load_actor(j,device="cpu"):
    assert device=="cpu" and j["use"]=="one"
    name=j["policy"]
    legacy=name in actor97.LEGACY
    assert legacy or name in actor97.GROUPS
    assert j["dir"]==("v056_fit92" if legacy else "v056_fit97")
    assert j["key"]==name+"_"+str(j["training"])
    path=checkpt(j)
    assert digest(path)==j["weights"]
    with patch.object(original90,"AUTHOR",PROJECT/original90.AUTHOR):
        m=robot92.restore92(path,device) if legacy else actor97.restore(path)
    assert m.name==name
    return m


class Actor:
    def __init__(self,j,device):
        self.net=load_actor(j)
        self.traces=[]

    @torch.inference_mode()
    def __call__(self,**x):
        x={k:v.cpu() for k,v in x.items()}
        y,ref,_,plan,which=actor97.step(self.net,x,None,"one")
        assert y.shape==(len(y),5,14) and which==0 and not plan[:,1:].count_nonzero()
        self.ref=ref
        row=dict(index=x["ids"],unit=x["skills"],correction=y-ref,plan=plan,
                 chosen_index=x["ids"].new_zeros(len(y)))
        self.traces.append({k:v.detach().numpy().copy() for k,v in row.items()})
        return y,y-ref,None,None,ref

    def reference(self,ids,goals):
        return self.ref


def replay(jobs):
    import audit93
    import live93
    from measure96 import enrich
    with patch.object(live93,"load_actor",load_actor),patch.object(robot92,"step92",actor97.step):
        data=audit93.verify(jobs)
    enrich(data["records"])
    return data
