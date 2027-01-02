"""A single causal packet, with a separately identified common-prefix intervention."""
from unittest.mock import patch
import numpy as np
import torch
import original90,robot92,policy116,dyn122,live117
from design65 import PROJECT
from baseline62 import digest
from schedule68 import checkpt

def frozen(j):
    assert digest(checkpt(j))==j["weights"]
    with patch.object(original90,"AUTHOR",PROJECT/original90.AUTHOR):
        if j["dir"]==dyn122.FIT:
            return dyn122.load_actor(j)
        return policy116.load_actor(j)

class Policy:
    absolute=False
    def __init__(self,j):
        assert j["use"]=="one" and not j["recovery"] and j["fallback"]
        self.name=j["policy"]
        self.core=frozen(dict(j,policy=j["low"]))
        self.prefix=frozen(j["prefix"]) if j.get("prefix") else None
        if "planner" in j:
            import plan127
            f=PROJECT/j["planner"]
            assert digest(f)==j["planner_sha"]
            self.core=plan127.load(f,j["mode127"],self.core)
        self.q=0
        self.extra={}
        # The storage frame is metres/radians/closure, common to prefix and suffix.
        self.norm_mean=self.norm_absolute_mean=torch.zeros(14)
        self.norm_std=self.norm_absolute_std=torch.ones(14)

    def predict_packet(self,x):
        prefix=self.prefix is not None and self.q<28
        net=self.prefix if prefix else self.core
        y,ref,mu=net.predict_packet(x)
        scale=net.norm_std
        torch.testing.assert_close(y,ref+mu.reshape_as(y)*scale+net.norm_mean,rtol=0.,atol=1.e-6)
        beta=(net if hasattr(net,"beta") else net.base).beta
        expected=live117.declared_reference("R12",beta,x)
        torch.testing.assert_close(ref,expected,atol=1.e-6,rtol=0.)
        self.extra=dict(actor_mu=mu,from_prefix=torch.full((len(y),),prefix,dtype=torch.bool))
        if hasattr(net,"last"):
            self.extra.update(net.last)
        self.q+=1
        return y,ref,(y-ref).flatten(-2)


def load_actor(j):
    return Policy(j)

def audited_step(m,x,cache,mode):
    return policy116.step(m,x,cache,mode)

class Actor(live117.Actor):
    def __init__(self,j,device):
        self.net=Policy(j)
        self.traces=[]
    @torch.inference_mode()
    def __call__(self,**x):
        ret=super().__call__(**x)
        self.traces[-1].update({k:v.cpu().numpy().copy() for k,v in self.net.extra.items()})
        return ret

def replay(jobs):
    with patch.multiple(live117,load_actor=load_actor,audited_step=audited_step,
                        COEFFICIENT={**live117.COEFFICIENT,**{j["policy"]:.125 for j in jobs}}):
        data=live117.replay(jobs)
    from scene121 import extract
    prefixes={}
    for j,b in zip(jobs,data["records"],strict=True):
        b["yellow"]=extract(b)
        d=PROJECT/"runs"/b["job"]
        with np.load(d/"deployed.npz") as z,np.load(d/"decisions.npz") as t:
            span=int(28 if j["prefix"] else 0)
            assert t["actor_mu"].shape==(10,114,70) and np.isfinite(t["actor_mu"]).all()
            np.testing.assert_array_equal(t["from_prefix"],np.arange(114)[None,:].repeat(10,axis=0)<span)
            if span:
                with np.load(d/"state.npz") as s:
                    prefixes[j["policy"]]={k:s[k][:160].swapaxes(0,1) for k in ("objects","arm","commands","links")}
                prefixes[j["policy"]].update({k:z[k][:,:29] for k in dyn122.ds.INPUT})
            if "planner" in j:
                b["planning"]=planning(j,z,t)
    if prefixes:
        data["match"]=match(prefixes)
    return data

def match(prefixes):
    reference=prefixes["R12"]
    result={}
    for g,snapshot in prefixes.items():
        diffs={k:np.abs(v.astype(float)-reference[k]).reshape(len(v),-1).max(-1) for k,v in snapshot.items()}
        result[g]=dict(maxima={k:float(x.max()) for k,x in diffs.items()},
                       match=np.logical_and.reduce([x<=1.e-6 for x in diffs.values()]).tolist())
    common=np.logical_and.reduce([x["match"] for x in result.values()]).tolist()
    return dict(groups=result,common=common,n=sum(common))

@torch.inference_mode()
def planning(j,z,t):
    m=load_actor(j)
    inputs={k:z[k] for k in dyn122.ds.INPUT}
    trace={k:t[k] for k in ("score","success","risk","cost","choice","goal","base_goal","z","u","gk","gs","active")}
    raw=z["raw"]
    assert trace["score"].shape==(10,114,2,9)
    ok=trace["active"]
    chosen=np.where(ok,trace["score"].argmax(-1),-1)
    np.testing.assert_array_equal(chosen,trace["choice"])
    displacement=[]
    for q in range(114):
        x={k:torch.as_tensor(v[:,q],dtype=torch.long if k in ("ids","skills") else torch.float32) for k,v in inputs.items()}
        y,_,_=m.predict_packet(x)
        for k,v in trace.items():
            np.testing.assert_allclose(v[:,q],m.extra[k].numpy(),rtol=1.e-4,atol=1.e-4,equal_nan=False)
        goal=torch.as_tensor(trace["goal"][:,q])
        actual=m.core.actor.predict_packet(x,goal=goal)[0]
        np.testing.assert_allclose(actual.numpy(),raw[:,q],rtol=1.e-4,atol=1.e-4)
        base=m.core.actor.predict_packet(x)[0]
        displacement.append((actual-base).reshape(10,5,2,7)[...,:3].norm(dim=-1).numpy()*1000)
    delta=np.stack(displacement,axis=1)
    return dict(choices=np.bincount(chosen[ok],minlength=9).tolist(),n=int(ok.sum()),
                changed_mm=float(delta.mean()),fifth_mm=float(delta[:,:,4].mean()),
                goal_change=float(np.linalg.norm(trace["goal"]-trace["base_goal"],axis=-1).mean()))
