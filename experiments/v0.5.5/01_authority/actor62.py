"""Causal three-task model. No epoch, frame index or future label on act()."""
import copy

import torch
from torch import nn
import torch.nn.functional as F
from intact import Intact, sigreg, gaussian_nll


class Temporal(nn.Module):
    """Shared per-view feature taps; five measured samples end at the action origin."""
    def __init__(self):
        super().__init__()
        self.view=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,96),nn.GELU())
        self.frame=nn.Sequential(nn.Linear(3*96+14,384),nn.LayerNorm(384),nn.GELU())
        self.temporal=nn.Sequential(nn.Linear(5*384,384),nn.GELU(),nn.Linear(384,384))
        self.norm=nn.LayerNorm(384)

    def single(self,dino,state):
        return self.frame(torch.cat((self.view(dino).flatten(-2),state),-1))

    def forward(self,dino,state,valid):
        f=self.single(dino,state)
        return self.norm(f[:,-1]+self.temporal((f*valid[...,None]).flatten(1)))


class Motion(nn.Module):
    def __init__(self,kind="shared"):
        super().__init__()
        self.encoder=Temporal()
        self.control=Intact()
        self.tasks=nn.Embedding(3,64)
        self.recent=nn.Sequential(nn.Linear(3*70,256),nn.GELU())
        self.goal=nn.Sequential(nn.Linear(992,768),nn.GELU(),nn.Linear(768,384))
        self.kind=kind
        if kind=="separate":
            self.more=nn.ModuleList([copy.deepcopy(self.control.actor) for _ in range(2)])
        elif kind=="adapt":
            self.residual=nn.ModuleList([nn.Sequential(nn.Linear(384,48),nn.GELU(),nn.Linear(48,384)) for _ in range(3)])
            for head in self.residual:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
        elif kind=="bc":
            self.bc=nn.Sequential(nn.Linear(3*384,1152),nn.GELU(),nn.Linear(1152,1088),
                                  nn.GELU(),nn.Linear(1088,140))
            self.control.actor.requires_grad_(False)
        elif kind=="end":
            self.endpoint=nn.Sequential(nn.Linear(3*384,1152),nn.GELU(),nn.Linear(1152,1088),
                                        nn.GELU(),nn.Linear(1088,28))
            self.control.actor.requires_grad_(False)
        elif kind!="shared":
            raise ValueError(kind)

    def stage(self,k):
        if k not in (1,2,3,4):raise ValueError(k)
        if k<4 and self.kind!="shared":raise ValueError("staged ablation uses shared heads")
        if k<4:
            self.requires_grad_(False)
            for part in (self.goal,self.tasks,self.recent):part.requires_grad_(True)
            if k>=2:self.control.actor.requires_grad_(True)
            if k>=3:self.control.action_encoder.requires_grad_(True)

    def distribution(self,z,intent,h,task):
        if self.kind=="shared":
            return self.control._distribution(z,intent,h)
        if self.kind=="end":
            mu,sd=self.endpoint(torch.cat((z,intent,h),-1)).chunk(2,-1)
            return mu[:,None],sd.clamp(-5,2)[:,None]
        if self.kind=="bc":
            out=self.bc(torch.cat((z,intent,h),-1))
        else:
            if self.kind=="adapt":
                branches=torch.stack([f(intent) for f in self.residual],1)
                intent=intent+branches[torch.arange(len(z),device=z.device),task]
                return self.control._distribution(z,intent,h)
            features=torch.cat((z,intent,z*intent,h),-1)
            all_heads=torch.stack([f(features) for f in [self.control.actor,*self.more]],1)
            out=all_heads[torch.arange(len(z),device=z.device),task]
        mean,logsd=out.chunk(2,-1)
        return mean.unflatten(-1,(5,14)),logsd.clamp(-5,2).unflatten(-1,(5,14))

    def forward(self,dino_seq,state_seq,valid_seq,time_seq,task,history,prev_action,tracking):
        z=self.encoder(dino_seq,state_seq,valid_seq)
        recent=self.recent(torch.cat([v.flatten(1) for v in (history,prev_action,tracking)],-1))
        # Historical hand motion is available; object/skill endpoint labels are masked.
        status=z.new_zeros((len(z),32))
        status[:,:5]=(time_seq-time_seq[:,-1:]).to(z.dtype)
        status[:,5:10]=valid_seq
        status[:,10:13]=z.new_tensor([.05,1.,1.])  # dt, real domain, action record proxy
        intent=self.goal(torch.cat((z,self.tasks(task),recent,torch.zeros_like(recent),status),-1))
        h=self.control.action_encoder(prev_action.flatten(1))
        mean,logsd=self.distribution(z,intent,h,task)
        return mean,logsd,z,h

    def objective(self,b,forward=True,inverse=True):
        task=b["task"]
        mu,logs,z,h=self(**{k:b[k] for k in INPUTS})
        y=b["action"]
        if self.kind=="end":
            if forward or inverse:raise ValueError("endpoint baseline has no auxiliary losses")
            y=y[:,-1:]
        direct=F.smooth_l1_loss(mu.float(),y)+.03*gaussian_nll(mu,logs,y)
        reg=sigreg(z[:,None],projections=32)
        loss=direct+.1*reg
        parts=dict(direct=direct.detach(),reg=reg.detach())
        if forward or inverse:
            # Training-only target embeddings. No path from these labels to act().
            with torch.no_grad():
                def target(prefix):
                    f=self.encoder.single(b[prefix+"_dino"],b[prefix+"_state"])
                    return self.encoder.norm(f)
                future=target("future")
                if inverse:end=target("long")
            if forward:
                pred=self.control.predict(z[:,None],y[:,None])[:,0]
                dynamics=F.mse_loss(pred.float(),future.float())
                loss=loss+dynamics
                parts["forward"]=dynamics.detach()
            if inverse:
                near,_=self.distribution(z,future-z,h,task)
                far,_=self.distribution(z,end-z,h,task)
                valid=b["long_valid"].float()
                local=F.smooth_l1_loss(near.float(),y)
                err=F.smooth_l1_loss(far.float(),y,reduction="none").mean((1,2))
                goal=(err*valid).sum()/valid.sum().clamp_min(1.)
                loss=loss+local+goal
                parts.update(local=local.detach(),goal=goal.detach())
        return loss,parts


INPUTS=("dino_seq","state_seq","valid_seq","time_seq","task","history","prev_action","tracking")
TARGETS=("future_dino","future_state","long_dino","long_state","long_valid","action")
