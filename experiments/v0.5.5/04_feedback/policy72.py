"""Observed TCP origin and the missing latent-forward-only cell."""
import torch
from dynamics69 import Dynamics

GROUPS=("BC","I00","Latent","Inv","Blind","Fwd","Split")
VAR={"Prior50":(.50,False),"Hand50":(.50,True),"Hand25":(.25,True),"Hand0":(0.,True)}
SEEDS=(721,722,723,724,725)
LOSSES=dict(BC="000",I00="000",Latent="100",Inv="001",Blind="101",Fwd="110",Split="111")


class Feedback(Dynamics):
    def __init__(self,variant,method):
        super().__init__("Blend","Fwd" if method=="Latent" else method)
        self.variant=variant
        self.method=method
        self.mix,self.measured=VAR[variant]
        self.forward_term,self.objects,self.inverse_term=[c=="1" for c in LOSSES[method]]
        self.register_buffer("xyz_only",torch.tensor([1.,1.,1.,0.,0.,0.,0.]*2))

    def forward(self,robot,prev,views,ids,skills,goals):
        _,raw,z,h,ref=super().forward(robot,prev,views,ids,skills,goals)
        if self.measured:
            # The fitted reference and previous command remain untouched outside XYZ.
            diff=(robot[:,-1:,:14]-prev[:,-1:])*self.scale*self.xyz_only
            ref=ref+(1-self.mix)*diff
        return ref+raw.float()*self.unit,raw,z,h,ref
