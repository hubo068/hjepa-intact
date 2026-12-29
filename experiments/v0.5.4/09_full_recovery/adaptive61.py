"""Frozen full-task grasp and alternate-arm candidates. The view-only arm stays fixed."""
import numpy as np
from retry61 import Retry61,_sl
from refine61 import shade
from settle59 import trajectory
from retryplus59 import raise_mm


class Adaptive61(Retry61):
    def observe(self,rgb):
        self.front=rgb

    def step(self,q,history,last,nominal,state):
        if 1<=q-self.start<=4 and self.c==1 and self.choice>=4:
            frame=shade(self.front,history[-1],self.c)
            history=[frame]
            self.front=None
        return super().step(q,history,last,nominal,state)

    def _plan(self,q,state,last,nominal):
        super()._plan(q,state,last,nominal)
        if not self.target or self.c!=0 or self.choice<4:return
        if self.lengths[1]==25:
            # Shift release forward for a close handover. Preserve the
            # newly selected grasp during transfer and clear above the table.
            self.motion,self.lengths=trajectory(self.motion,self.goal,self.home[_sl(self.arm)],
                                                self.u,"parallel")
            n=self.lengths[-1]-10
            self.motion.reshape(-1,7)[-n:,2]+=.001*raise_mm(50*np.arange(1,n+1)/n)
            self.target["earlier_release"]=True
