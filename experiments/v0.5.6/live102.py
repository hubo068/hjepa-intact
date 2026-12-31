"""Ordinary one-packet policy and independent recurrent observation review."""
from unittest.mock import patch
import torch
import original90
import robot92
import net101
from baseline62 import digest
from schedule68 import checkpt
from design65 import PROJECT


def load_actor(j,device="cpu"):
    assert device=="cpu" and j["use"]=="one"
    name=j["policy"]
    assert name in net101.LEGACY+net101.GROUPS
    assert j["dir"] in ("v056_fit92","v056_fit97","v056_fit101")
    assert j["key"]==name+"_"+str(j["training"])
    path=checkpt(j)
    assert digest(path)==j["weights"]
    with patch.object(original90,"AUTHOR",PROJECT/original90.AUTHOR):
        m=net101.restore(path,device)
    assert m.name==name
    return m


class Actor:
    def __init__(self,j,device):
        self.net=load_actor(j)
        self.traces=[]

    @torch.inference_mode()
    def __call__(self,**x):
        x={k:v.cpu() for k,v in x.items()}
        y,ref,_,plan,which=net101.step(self.net,x,None,"one")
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
    with patch.object(live93,"load_actor",load_actor),patch.object(robot92,"step92",net101.step):
        data=audit93.verify(jobs)
    enrich(data["records"])
    import vision100
    from trace87 import inspect
    starts={}
    for j,b in zip(jobs,data["records"]):
        folder=PROJECT/"runs"/b["job"]
        v=vision100.audit(folder,j["fallback"])
        b["source"][vision100.RECORD]=v["sha"]
        b["locator"]=v
        extra=inspect(folder,b,starts)
        assert max(extra["first"].values())<1e-6
        b["objects"]=extra["rows"]
        from science_checks import load
        tracks=load(folder/vision100.RECORD)["tracks"]
        for i,r in enumerate(b["rows"]):
            r["visual"]=[dict(direct=decision["direct"],used=decision["used"],eligible=decision["eligible"])
                         for decision in tracks[i]["decisions"]]
            assert [x["direct"] or x["used"] for x in r["visual"]]==r["targets"]
    return data
