"""Can the frozen INTACT actor reach explicit, visually estimated short goals?
Only the last XYZ and grip per arm are constrained. No simulator state enters here.
"""
import numpy as np
import torch

from fit04 import Live04
from adapt04 import LearnedTrack,network

DIMS=[0,1,2,6,7,8,9,13]


class Refined:
    def __init__(self,actor,tracker_file,interpolate):
        self.actor=actor
        self.actor.model.requires_grad_(False)
        head=network()
        head.load_state_dict(torch.load(tracker_file,weights_only=True,map_location="cpu"))
        self.plan=LearnedTrack(head.eval())
        self.interp=interpolate
        self.reset()

    def reset(self):
        self.actor.reset()
        self.plan.reset()
        self.diag=[]
        self.stage=self.plan.stage
        self.fail=None
        self.transitions=self.plan.transitions

    def step(self,images,state):
        target=self.plan.step(images,state)[-1]
        self.stage=self.plan.stage
        self.fail=self.plan.fail
        # Visual subgoal uses image and measured pose only. Initialize with trained residual.
        raw=self.actor.step(images,state)
        z,h,delta=[v.float().clone().detach() for v in self.actor.latest]
        goal=((torch.tensor(target,device=z.device)-self.actor.am)/self.actor.std)[DIMS]
        initial=delta.clone()
        eye=torch.eye(len(DIMS),device=z.device)
        ctrl=self.actor.model.control
        # Damped least squares in the latent space, holding all model parameters fixed.
        for _ in range(5):
            delta=delta.detach().requires_grad_()
            y=ctrl.direct(z,z+delta,h)[0,-1,DIMS]
            jac=torch.autograd.grad(y,delta,grad_outputs=eye,is_grads_batched=True)[0][:,0]
            step=jac.T@torch.linalg.solve(jac@jac.T+.0001*eye,goal-y.detach())
            delta=delta.detach()+step*torch.clamp(12./step.norm().clamp_min(1e-6),max=1.)
        with torch.no_grad():
            cmd=(ctrl.direct(z,z+delta,h)[0]*self.actor.std+self.actor.am).cpu().numpy()
        self.diag.append(dict(latent_shift=float((delta-initial).norm()),
             initial_absolute_xyz=float(np.abs(raw[-1,[0,1,2,7,8,9]]-target[[0,1,2,7,8,9]]).mean()),
             final_absolute_xyz=float(np.abs(cmd[-1,[0,1,2,7,8,9]]-target[[0,1,2,7,8,9]]).mean()),
             terminal_target=target.tolist(),actor=cmd.tolist()))
        if not np.isfinite(cmd).all(): raise ValueError("Invalid action")
        # Test the full actor sequence separately from a linear servo to its endpoint.
        if self.interp: return np.linspace(state,cmd[-1],6,dtype=np.float32)[1:]
        return cmd
