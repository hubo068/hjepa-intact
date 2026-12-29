"""Task-relative full dual-arm policies. No manipulation rules in the decoder."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from intact import Intact, sigreg
from sensor65 import BINS, SPAN, SCALE, TASKS

INPUT = ("robot","prev","views","ids","skills","goals")
METHODS = ("Affine","BC","I00","I10","I01","I11","Weak","Split","Direct","NoGoal")
# Normalize output residuals in TCP meters, rotation log radians and closure.
UNIT = [.009,.009,.009,.15,.15,.15,.09]


def affine_fit(data):
    """Robust per-dispatch linear BC in observed block/paper coordinates.

    The idle token has an independent intercept for each arm. All other
    intercepts and regressors are fitted only from accepted training traces.
    No validation or screen exemplar is stored in the model.
    """
    y=data["y"].reshape(-1,5,2,7).transpose(0,2,1,3)
    ids=data["ids"].reshape(-1,2)
    g=data["goals"].reshape(-1,2,4)
    beta=np.zeros((2,BINS,5,35))
    for a in range(2):
        for k in np.unique(ids[:,a]):
            ix=ids[:,a]==k
            v=y[ix,a].reshape(ix.sum(),35).astype(float)
            x=np.column_stack([np.ones(ix.sum()),g[ix,a]*10.])
            assert len(v)>=5
            penalty=np.diag([1.e-8,.005,.005,.05,.05])
            w=np.ones(len(v))
            for _ in range(4):
                xt=x.T*w
                b=np.linalg.solve(xt@x+penalty,xt@v)
                diff=((x@b-v).reshape(-1,5,7)/np.array(UNIT))
                w=1./np.maximum(1.,np.linalg.norm(diff,axis=2).mean(1))
            beta[a,k]=b
    return beta.astype(np.float32)


class Policy(nn.Module):
    def __init__(self,group):
        super().__init__()
        assert group in METHODS
        self.group=group
        self.register_buffer("beta",torch.zeros(2,BINS,5,35))
        self.register_buffer("unit",torch.tensor((SCALE.tolist() if group=="Direct" else UNIT)*2))
        self.register_buffer("scale",torch.tensor(SCALE.tolist()*2))
        self.control=Intact()
        self.phase=nn.Embedding(BINS,48)
        self.vision=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,32),nn.GELU())
        self.fuse=nn.Sequential(nn.Linear(140+96,384),nn.LayerNorm(384),nn.GELU(),
                                nn.Linear(384,384),nn.LayerNorm(384))
        # Per hand: dispatch history, skill, color, active side, relative
        # block and paper, hand-to-object and target-to-object displacement.
        self.intent=nn.Sequential(nn.Linear(384+2*(48+5+3+2+8),768),nn.GELU(),nn.Linear(768,384))
        if group=="BC":
            self.control.actor.requires_grad_(False)
            self.bc=nn.Sequential(nn.Linear(1152,1152),nn.GELU(),nn.Linear(1152,1088),
                                  nn.GELU(),nn.Linear(1088,140))
        if group in ("Split","Direct","NoGoal"):
            self.inverse=copy.deepcopy(self.control.actor)

    def reference(self,ids,goals):
        arm=torch.arange(2,device=ids.device)
        w=self.beta[arm,ids]
        x=torch.cat((torch.ones_like(goals[:,:,:1]),goals*10.),-1)
        # Keep learned metric coordinate transforms in float32.
        with torch.autocast(device_type=goals.device.type,enabled=False):
            y=(x.float().unsqueeze(2)@w.float()).reshape(-1,2,5,7)
        return y.transpose(1,2).reshape(-1,5,14)

    def embed(self,robot,views):
        return self.fuse(torch.cat([robot.flatten(1),self.vision(views.float()).flatten(1)],1))

    def signals(self,ids,skills,goals,robot):
        flags=(ids>0).float().unsqueeze(-1)
        color=F.one_hot(((ids-1)//SPAN).clamp_min(0),3)*flags
        arm=torch.eye(2,device=ids.device)[None]*flags
        hand=(robot[:,-1,:14]*self.scale).reshape(-1,2,7)[...,:2]
        rel=torch.cat([goals, (goals[...,:2]-hand)*flags, goals[...,2:]-goals[...,:2]],-1)
        return torch.cat([self.phase(ids),F.one_hot(skills,len(TASKS)).float(),color,arm,rel*5.],-1)

    def forward(self,robot,prev,views,ids,skills,goals):
        if self.group=="NoGoal":
            goals=torch.zeros_like(goals)
        ref=self.reference(ids,goals)
        if self.group=="Direct":
            ref=torch.zeros_like(ref)
        if self.group=="Affine":
            return ref,None,None,None,None
        z=self.embed(robot,views)
        cond=self.signals(ids,skills,goals,robot).flatten(1)
        intent=self.intent(torch.cat([z,cond],1))
        h=self.control.action_encoder(prev.flatten(1))
        if self.group=="BC":
            raw=self.bc(torch.cat([z,intent,h],-1))[:,:70].reshape(-1,5,14)
        else:
            raw=self.control._distribution(z,intent,h)[0]
        return ref+raw.float()*self.unit,raw,z,h,ref

    def objective(self,b):
        y=b["y"]
        mean,raw,z,h,ref=self(**{k:b[k] for k in INPUT})
        target=(y-ref)/self.unit
        def diff(a,b):
            return F.smooth_l1_loss(a.float(),b.float(),reduction="none")
        # Emphasize TCP accuracy and closure. Match all five steps of both hands.
        err=diff(raw,target)
        direct=err.mean()+.5*err.reshape(-1,2,7)[...,:3].mean()
        continuity=diff(raw[:,1:]-raw[:,:-1],target[:,1:]-target[:,:-1]).mean()
        loss=direct+.25*continuity+.01*sigreg(z[:,None],projections=32)
        log={"direct":direct.detach(),"smooth":continuity.detach()}
        fw=self.group in ("I10","I11","Weak","Split","Direct","NoGoal")
        inv=self.group in ("I01","I11","Weak","Split","Direct","NoGoal")
        if fw or inv:
            with torch.no_grad():
                future=self.embed(b["next_robot"],b["next_views"])
                if inv:
                    far=self.embed(b["far_robot"],b["far_views"])
            if fw:
                pred=self.control.predict(z[:,None],(y/self.scale)[:,None])[:,0]
                dyn=((pred.float()-future.float())**2).mean(1)
                dyn=(dyn*b["next_valid"]).sum()/b["next_valid"].sum().clamp_min(1.)
                loss=loss+dyn
                log["forward"]=dyn.detach()
            if inv:
                reader=getattr(self,"inverse",self.control.actor)
                weight=.1 if self.group in ("Weak","Split","Direct","NoGoal") else 1.
                for name,future_z,mask in [("near",future,b["next_valid"]),("far",far,b["far_valid"])]:
                    g=future_z-z
                    val=reader(torch.cat([z,g,z*g,h],-1))[:,:70].reshape_as(y)
                    value=(diff(val,target).mean((1,2))*mask).sum()/mask.sum().clamp_min(1.)
                    loss=loss+weight*value
                    log[name]=value.detach()
        return loss,log
