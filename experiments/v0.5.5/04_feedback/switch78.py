"""Boundary-aware decoder. No elapsed time or hardcoded transition points."""
from switch74 import Switch74, colors, SPAN
import torch


class Switch78(Switch74):
    @torch.inference_mode()
    def update(self,robot,prev,ids,goals):
        # Emissions of the new target at the starting pose can resemble a
        # completed retreat. A fresh task starts at the first latent state.
        # Do not turn an impossible 1 -> 4 jump into spurious 1 -> 2 evidence.
        old=self.previous
        token,unit=super().update(robot,prev,ids,goals)
        color,phase,_,x=self.previous
        emission=self.net.emission(x)
        suggestion=emission[...,SPAN:].argmax(-1)+1
        active=color>0
        if old is not None:
            before,_,last,_=old
            same=(color==before)&active
            phase=torch.where(same,phase,0)
            unit=torch.where(same,last+(suggestion==last+1).long(),active.long())
        else:
            phase=torch.zeros_like(ids)
            unit=active.long()
        self.previous=color,phase,unit,x
        return torch.where(active,1+(color-1)*SPAN+phase,0),unit
