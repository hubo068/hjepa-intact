"""Causal four-way reference x clock pilot and action-space controls.

Only dispatch availability and object identity may survive sanitizing an event
condition. No array here carries a physical label from an evaluation episode.
"""
import torch
from torch import nn
from torch.nn import functional as F
from policy72 import Feedback
from sensor65 import SPAN
from net65 import INPUT

# Mode, reference origin, use of learned progress, auxiliary loss.
CONFIG={
    "Ref25":("Hand25",False,"Fwd"),
    "Command":("Hand0",False,"Fwd"),
    "Hand":("Hand0",False,"Fwd"),
    "Center":("Hand0",False,"Fwd"),
    "Event25":("Hand25",True,"Fwd"),
    "Event0":("Hand0",True,"Fwd"),
    "PriorEvent":("Hand0",True,"Fwd"),
    "I00Event":("Hand0",True,"I00"),
    "BCEvent":("Hand0",True,"BC"),
}
SEED=841
STEPS=1500


def observed(robot,prev,goals,views,active):
    # Arm-local samples. No task/color index, elapsed time or stage number.
    n=len(robot)
    def reshape(x):
        return x.reshape(n,5,2,7).transpose(1,2)
    hand=reshape(robot[...,:14])
    command=reshape(prev)
    xy=hand[...,-1,:2]*hand.new_tensor([.15,.26])
    offsets=(goals.reshape(n,2,2,2)-xy.unsqueeze(2)).reshape(n,2,4)
    v=views.float().reshape(n,3,24,16).mean(-1)
    feat=torch.cat([hand.flatten(2),reshape(robot[...,14:]).flatten(2),
                    command.flatten(2),goals*5,offsets*5,v[:,1:],
                    v[:,:1].expand(-1,2,-1),active.float().unsqueeze(-1)],-1)
    assert feat.shape==(n,2,162)
    return feat.float()


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(162))
        self.register_buffer("scale",torch.ones(162))
        self.features=nn.Sequential(nn.Linear(162,256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.held=nn.Linear(192,1)
        self.stage=nn.Linear(193,SPAN+4)
        self.prior=nn.Linear(193,35)

    def forward(self,x):
        h=self.features(((x-self.mean)/self.scale).clamp(-6,6))
        held=self.held(h)
        z=torch.cat([h,held.sigmoid()],-1)
        p=self.stage(z)
        a=self.prior(z).reshape(-1,2,5,7).transpose(1,2).reshape(-1,5,14)
        return p[...,:SPAN],p[...,SPAN:],held.squeeze(-1),a


def tokens(ids,phase_logits,skill_logits):
    active=ids>0
    color=(ids-1)//SPAN
    phase=phase_logits.argmax(-1)
    skill=skill_logits.argmax(-1)+1
    return (1+color*SPAN+phase)*active,skill*active


class Motion(Feedback):
    def __init__(self,name):
        base,learned,method=CONFIG[name]
        super().__init__(base,method)
        self.name=name
        self.learned=learned
        self.observer=Observer().requires_grad_(False)
        if name=="Command":
            self.measured=False

    def condition84(self,robot,prev,views,ids,skills,goals):
        if not self.learned:
            return ids,skills,None
        with torch.no_grad(),torch.autocast(device_type=robot.device.type,enabled=False):
            v=observed(robot,prev,goals,views,ids>0)
            p,u,held,prior=self.observer(v)
            index,skill=tokens(ids,p,u)
        return index,skill,prior

    def forward(self,robot,prev,views,ids,skills,goals):
        index,skill,prior=self.condition84(robot,prev,views,ids,skills,goals)
        return self.issue(robot,prev,views,index,skill,goals,prior)

    def issue(self,robot,prev,views,index,skill,goals,prior=None):
        _,raw,z,h,ref=super().forward(robot,prev,views,index,skill,goals)
        if self.name=="Center":
            # Measured origin plus one-quarter of the current block XY displacement.
            # Fixed geometric diagnostic, applied to every active hand/skill.
            a=ref.view(-1,5,2,7).clone()
            xy=a[...,:2]
            a[...,:2]=xy+.25*(goals[:,None,:,:2]-xy)*(index[:,None,:,None]>0)
            ref=a.reshape(-1,5,14)
        if self.name=="PriorEvent":
            # The entire prior is observed-state conditioned and is independently frozen.
            assert prior is not None
            ref=ref+prior*self.unit
        return ref+raw.float()*self.unit,raw,z,h,ref


def fit_observer(data):
    from dataset69 import tensors
    import numpy as np
    torch.manual_seed(840)
    x=tensors(data,"cpu")
    ids=x["ids"].long()
    active=ids>0
    # Supervise only successfully demonstrated action segments. All positions
    # and masks below are training targets, never input features.
    eligible=active & x["teach"].bool()
    features=observed(x["robot"],x["prev"],x["goals"],x["views"],active)
    m=Observer()
    m.mean.copy_(features[active].mean(0))
    m.scale.copy_(features[active].std(0).clamp_min(.03))
    phase=(ids-1)%SPAN
    skill=x["skills"].long()-1
    held=x["object_risk"][...,0]
    idx=torch.where(eligible.any(-1))[0]
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00004)
    logs=[]
    from net65 import UNIT,SCALE
    scale=torch.tensor(SCALE.tolist()*2).float()
    unit=torch.tensor(UNIT*2).float()
    base=x["prev"][:,-1,:]*scale
    mask=torch.tensor([1,1,1,0,0,0,0]*2,dtype=torch.bool)
    base=torch.where(mask,x["robot"][:,-1,:14]*scale,base)
    target=(x["y"]-base[:,None])/unit
    for step in range(STEPS):
        ix=idx[torch.randint(len(idx),(192,))]
        p,u,h,delta=m(features[ix]+.004*torch.randn_like(features[ix]))
        use=eligible[ix]
        act=F.smooth_l1_loss(delta,target[ix],reduction="none").view(-1,5,2,7).mean((1,3))
        loss=F.cross_entropy(p[use],phase[ix][use])+F.cross_entropy(u[use],skill[ix][use])
        loss=loss+.4*F.binary_cross_entropy_with_logits(h[use],held[ix][use])+act[use].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True)
        if step in (0,STEPS-1):
            norms=[float(layer.weight.grad.norm()) for layer in (m.stage,m.held,m.prior)]
            assert min(norms)>0
            logs.append(dict(step=step+1,loss=loss.item(),gradients=norms))
        opt.step()
        scheduler.step()
    return m.eval(),dict(logs=logs,examples=int(eligible.sum()),seeds=len(np.unique(data["seed"])))


@torch.inference_mode()
def assess(m,data):
    from dataset69 import tensors
    x=tensors(data,"cpu")
    ids=x["ids"].long()
    a=ids>0
    p,u,h,_=m(observed(x["robot"],x["prev"],x["goals"],x["views"],a))
    ii,sk=tokens(ids,p,u)
    held=x["object_risk"][...,0].bool()
    return dict(active=int(a.sum()),phase=int(((ii==ids)&a).sum()),skill=int(((sk==x["skills"])&a).sum()),
                held=int((held&a).sum()),tp=int(((h>0)&held&a).sum()),fp=int(((h>0)&~held&a).sum()))
