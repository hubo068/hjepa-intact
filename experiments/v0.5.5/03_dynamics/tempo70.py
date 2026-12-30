"""Causal progress ablation, the dispatch colour is the sole scheduler input.

The monotone filter has a deliberate bias for a one-packet advance. We log
holds, skips and deviations from the usual clock instead of calling it free.
"""
import torch
from control68 import colors,SPAN


class Progress:
    def __init__(self,mode):
        assert mode in ("Observe","Filter")
        self.mode=mode
        self.previous=None

    def update(self,ids,evidence):
        c=colors(ids)
        active=c>0
        estimate=evidence.argmax(-1)
        if self.mode=="Filter":
            old=torch.zeros_like(ids) if self.previous is None else self.previous
            same=(colors(old)==c)&active
            last=(old-1)%SPAN
            # Emission likelihood tempered because neighbouring packets are
            # correlated. Stay, advance, skip one. Reset on new dispatch.
            choice=last[...,None]+torch.arange(3,device=ids.device)
            prob=evidence.gather(-1,choice.clamp_max(SPAN-1)).float()/2.
            prior=prob.new_tensor([.10,.80,.10]).log()
            score=(prob+prior).masked_fill(choice>=SPAN,float("-inf"))
            estimate=torch.where(same,last+score.argmax(-1),0)
        token=torch.where(active,(c-1)*SPAN+1+estimate,0)
        unit=1+(estimate>=23).long()+(estimate>=32).long()+(estimate>=39).long()
        self.previous=token
        return token,torch.where(active,unit,0)
