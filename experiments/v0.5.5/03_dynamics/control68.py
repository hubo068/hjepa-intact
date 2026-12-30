"""Full dual-arm output. The time ablations anonymize the token BEFORE every use."""
import torch
from torch import nn
from torch.nn import functional as F
from net65 import Policy, UNIT
from sensor65 import SPAN, SCALE

# Reference weight, scale, origin of unreferenced part, progress input.
VARIANTS = dict(
    RefN=(1., "narrow","zero","clock"), RefW=(1.,"wide","zero","clock"),
    AbsN=(0., "narrow","zero","clock"), AbsW=(0.,"wide","zero","clock"),
    Blend=(.5,"narrow","last","clock"), Delta=(0.,"narrow","last","clock"),
    Coarse=(0.,"narrow","last","skill"), Free=(0.,"narrow","last","color"),
    Sense=(1.,"narrow","last","infer"), Soft=(.75,"narrow","last","infer"),
    Mostly=(.75,"narrow","last","clock"), Hidden=(1.,"narrow","last","hidden"))


def colors(ids):
    return torch.where(ids>0, 1+(ids-1)//SPAN, 0)


class Stage(nn.Module):
    """Infer progress from causal arm measurements and previous commands only."""
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(5*42+16,512),nn.SiLU(),nn.Linear(512,384),
                                nn.SiLU(),nn.Linear(384,2*SPAN))

    def forward(self,robot,prev,ids,goals):
        # Input deliberately excludes packet number, one-hot skill and phase.
        label=F.one_hot(colors(ids),4).float()
        x=torch.cat((robot.flatten(1),prev.flatten(1),label.flatten(1),goals.flatten(1)*5),1)
        return self.head(x).view(-1,2,SPAN)


def condition(kind,robot,prev,ids,skills,goals,stage):
    color=colors(ids)
    valid=color>0
    base=(color-1)*SPAN+1
    if kind=="infer":
        with torch.autocast(device_type=robot.device.type,enabled=False):
            u=stage(robot.float(),prev.float(),ids,goals.float()).argmax(-1)
        clock=torch.where(valid,base+u,0)
        unit=1+(u>=23).long()+(u>=32).long()+(u>=39).long()
        return clock,torch.where(valid,unit,0)
    if kind=="skill":
        return torch.where(valid,base,0),skills
    if kind in ("color","hidden"):
        return torch.where(valid,base,0),torch.zeros_like(skills)
    assert kind=="clock"
    return ids,skills


class Driver(Policy):
    def __init__(self, variant, bc=False):
        super().__init__("BC" if bc else "Split")
        self.variant=variant
        self.mix,size,self.origin,self.timing=VARIANTS[variant]
        self.unit.copy_(torch.tensor((UNIT if size=="narrow" else SCALE.tolist())*2))
        self.stage=Stage().requires_grad_(False)
        self.progress=None

    def forward(self,robot,prev,views,ids,skills,goals):
        raw_time=ids
        ids,skills=condition(self.timing,robot,prev,ids,skills,goals,self.stage)
        self.progress=(ids.detach(),skills.detach())
        if self.mix:
            ref=self.reference(raw_time if self.timing=="hidden" else ids,goals)
        else:
            ref=robot.new_zeros((len(robot),5,14))
        if self.mix<1 and self.origin=="last":
            ref=self.mix*ref+(1-self.mix)*prev[:,-1:]*self.scale
        z=self.embed(robot,views)
        cond=self.signals(ids,skills,goals,robot).flatten(1)
        intent=self.intent(torch.cat([z,cond],1))
        h=self.control.action_encoder(prev.flatten(1))
        if self.group=="BC":
            raw=self.bc(torch.cat([z,intent,h],-1))[:,:70].reshape(-1,5,14)
        else:
            raw=self.control._distribution(z,intent,h)[0]
        return ref+raw.float()*self.unit,raw,z,h,ref
