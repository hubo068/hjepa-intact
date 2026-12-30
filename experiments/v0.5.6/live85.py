"""Identical 5x14 actor execution and transparent mixed-progress diagnostics."""
from pathlib import Path
import numpy as np
import torch
from design65 import PROJECT
from baseline62 import digest
from policy72 import Feedback
from policy84 import Motion
from sensor65 import Vision,SPAN,detect,backproject
from switch78 import Switch78


def choose(mask, label, fixed, predicted):
    # Different hands may be on different dispatches; never reroute an
    # overlapping older hand just because a new object has been assigned.
    idx=(label-1)//SPAN
    flags=torch.tensor([ch=="S" for ch in mask],device=label.device)
    use=(label>0)&flags[idx.clamp_min(0)]
    return tuple(torch.where(use,b,a) for a,b in zip(fixed,predicted))


def load_actor(j,device="cpu"):
    path=PROJECT/"weights"/j["dir"]/(j["key"]+".pt")
    assert digest(path)==j["weights"]
    m=Motion(j["key"]) if j["dir"]=="v056_motion84" else Feedback("Hand25",j["method"])
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return m.eval().to(device)


class Actor:
    def __init__(self,j,device):
        self.net=load_actor(j,device)
        self.j=j
        self.traces=[]
        if "route" in j:
            p=PROJECT/j["switch"]
            assert digest(p)==j["switch_sha"]
            self.switch=Switch78(p,device)

    def __call__(self,**x):
        if "route" in self.j:
            visible=x["ids"]
            sanitized=torch.where(visible>0,1+SPAN*((visible-1)//SPAN),0)
            proposed=self.switch.update(x["robot"],x["prev"],sanitized,x["goals"])
            idx,sk=choose(self.j["route"],visible,(visible,x["skills"]),proposed)
            x=dict(x,ids=idx,skills=sk)
        y,raw,z,h,base=self.net(**x)
        if self.j["policy"]=="Only25":
            raw=torch.zeros_like(raw)
            y=base
        self.ref=base
        index,unit=self.net.progress
        self.traces.append({k:v.detach().cpu().numpy() for k,v in
              dict(index=index,unit=unit,correction=raw.float()*self.net.unit).items()})
        return y,raw,z,h,base

    def reference(self,ids,goals):
        return self.ref


class Tracking(Vision):
    """Diagnostic detector refresh. Require consistent, nearby image evidence.
    This does not inspect elapsed skill progress, object state, or contacts.
    """
    def __init__(self):
        super().__init__()
        self.recent=[[] for _ in range(3)]

    def step(self,q,front):
        ids,skills,goal=super().step(q,front)
        if not ids.any():
            return ids,skills,goal
        r=self.history[-1]
        if r is None:
            r=detect(front)
        for a,token in enumerate(ids):
            if not token:
                continue
            c=(token-1)//SPAN
            if r[c,0,2]<.65:
                self.recent[c].clear()
                continue
            p=backproject(r[c,0,:2],-.220)[:2]
            history=self.recent[c]
            history.append(p)
            del history[:-3]
            if len(history)==3:
                xy=np.median(history,axis=0)
                if np.linalg.norm(history-xy,axis=-1).max()<.012 and np.linalg.norm(xy-self.pick[c])<.08:
                    self.pick[c]=xy
                    goal[a,:2]=xy
        return ids,skills,goal
