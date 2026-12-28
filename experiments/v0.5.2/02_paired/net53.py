"""Paired, 30 Hz model. Reuse V0.5 task heads and INTACT mean-action decoder.
The extra projection enters the first hidden layer, not the decoded action.
"""
import torch,hashlib
from torch import nn
from pathlib import Path
from skillfit50 import head
from space53 import FEATURES

class Goal53(nn.Module):
    def __init__(self,bc):
        super().__init__()
        self.trunk=head('bc' if bc else 'intact')
        self.features=nn.Linear(FEATURES,1024,bias=False)
        self.bc=bc
    def forward(self,ctrl,z,anchor,prev,x,extra):
        # Downweight out-of-domain proprioception, preserving causal visual/motion inputs.
        original=torch.cat([.15*z,.15*anchor,.15*(prev-anchor[:,None]).flatten(1)*5,.35*x],1)
        v=self.trunk[0](original)+self.features(extra)
        for layer in list(self.trunk.children())[1:]:v=layer(v)
        if self.bc:return v.reshape(-1,5,14)[:,:,7:]
        # The actor itself emits all seven right-hand channels at all five times.
        rep=.15*z
        return ctrl.direct(rep,rep+v,.15*prev)[:,:,7:]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def restore53(ctrl,p):
    d=torch.load(p,map_location=next(ctrl.parameters()).device,weights_only=True)
    if d['version']!='v052p' or d['group'] not in ('Abs','One','Head','Full','BC','Random'):
        raise ValueError('unexpected paired policy')
    net=Goal53(d['group']=='BC').to(next(ctrl.parameters()).device)
    net.load_state_dict(d['net'],strict=True)
    ctrl.actor.load_state_dict(d['actor'],strict=True)
    ctrl.action_encoder.load_state_dict(d['encoder'],strict=True)
    ctrl.requires_grad_(False).eval()
    return net.eval().requires_grad_(False),d['group']
