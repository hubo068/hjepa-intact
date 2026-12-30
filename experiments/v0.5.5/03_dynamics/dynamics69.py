"""A matched 2x2 of latent+object forward and visual inverse supervision."""
import torch
from torch import nn
from torch.nn import functional as F
from net65 import INPUT
from intact import sigreg
from control68 import Driver

METHODS=("BC","I00","Fwd","Inv","Split","Blind","Clean")
REG=128


def normalize(v,mask):
    return (v*mask).sum()/mask.sum().clamp_min(1.)


class Dynamics(Driver):
    def __init__(self,variant,method):
        assert method in METHODS
        super().__init__(variant,method=="BC")
        self.method=method
        self.forward_term=method in ("Fwd","Split","Blind","Clean")
        self.inverse_term=method in ("Inv","Split","Blind","Clean")
        self.objects=method in ("Fwd","Split","Clean")
        self.frame=nn.Sequential(nn.Linear(96,384),nn.LayerNorm(384))
        self.outcome=nn.Sequential(nn.Linear(384+132,384),nn.LayerNorm(384),nn.GELU(),
                                   nn.Linear(384,256),nn.GELU(),nn.Linear(256,32))
        self.register_buffer("offset",torch.tensor([.10,-.25,-.16,0.,0.,0.]))
        self.register_buffer("width",torch.tensor([.14,.22,.09,.16,.22,.16]))

    def predict(self,z,commands,goals,robot,ids,skills):
        # Only the contemplated five-step action, also for the +20 prediction.
        pred=self.control.predict(z[:,None],(commands/self.scale)[:,None])[:,0]
        cond=self.signals(ids,skills,goals,robot).flatten(1)
        a=self.outcome(torch.cat([pred,cond],-1)).view(-1,2,2,8).float()
        return pred,a

    def forecast(self,b,commands):
        robot,views=b["robot"],b["views"]
        self(**{k:b[k] for k in INPUT})
        ids,skills=self.progress
        z=self.embed(robot,views)
        _,p=self.predict(z,commands,b["goals"],robot,ids,skills)
        return p[...,:6]*self.width+self.offset,p[...,6].sigmoid(),p[...,7].sigmoid()

    def image(self,views):
        return self.frame(self.vision(views.float()).flatten(1))

    def objective(self,b):
        _,raw,z,h,ref=self(**{k:b[k] for k in INPUT})
        y=b["y"]
        target=(y-ref)/self.unit
        # The outcome-only portion must never contribute to imitation.
        mask=b["teach"][:REG]
        def errors(p,t):
            x=F.smooth_l1_loss(p.float(),t.float(),reduction="none")
            return x.reshape(len(x),-1,2,7)
        e=errors(raw[:REG],target[:REG])
        direct=normalize(e.mean((1,3))+.5*e[...,:3].mean((1,3)),mask)
        de=errors(raw[:REG,1:]-raw[:REG,:-1],target[:REG,1:]-target[:REG,:-1])
        smooth=normalize(de.mean((1,3)),mask)
        loss=direct+.25*smooth+.01*sigreg(z[:REG,None],projections=32)
        metrics=dict(action=direct.detach(),smooth=smooth.detach())
        if self.forward_term:
            ids,skills=self.progress
            pred,a=self.predict(z,y,b["goals"],b["robot"],ids,skills)
            with torch.no_grad():
                z1=self.embed(b["next_robot"],b["next_views"])
            dyn=normalize((pred.float()-z1.float()).square().mean(1),b["next_valid"])
            loss=loss+dyn
            metrics["forward"]=dyn.detach()
            if self.objects:
                target_xyz=(b["object_future"]-self.offset)/self.width
                err=F.smooth_l1_loss(a[...,:6],target_xyz,reduction="none",beta=.1)
                pos=normalize(err[...,:3].mean(-1),b["object_valid"])
                rel=normalize(err[...,3:].mean(-1),b["object_valid"])
                hold=normalize(F.binary_cross_entropy_with_logits(
                    a[...,6],b["object_hold"],reduction="none"),b["object_valid"])
                lost=normalize(F.binary_cross_entropy_with_logits(
                    a[...,7],b["object_lost"],reduction="none"),b["object_risk"])
                loss=loss+.2*(pos+rel)+.1*hold+.05*lost
                metrics.update(position=pos.detach(),relative=rel.detach(),hold=hold.detach(),lost=lost.detach())
        if self.inverse_term:
            # Future imagery is a detached target. No future action, wrist
            # measurement or tracking error is passed into the inverse reader.
            current=self.image(b["views"][:REG])
            for word in ("next","far"):
                with torch.no_grad():
                    future=self.image(b[word+"_views"][:REG])
                g=future-current
                inv=self.inverse(torch.cat((z[:REG],g,z[:REG]*g,h[:REG]),-1))
                v=errors(inv[:,:70].reshape(-1,5,14),target[:REG]).mean((1,3))
                term=normalize(v,mask*b[word+"_valid"][:REG,None])
                loss=loss+.1*term
                metrics[word]=term.detach()
        return loss,metrics
