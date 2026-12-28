"""A separate, first-attempt-only depth check. Never changes v53d or live."""
import numpy as np
import trial56
from edge56 import EdgeCorrector,DOWN_LIMIT,RAMP
from score51 import _tcp

class DepthCheck(EdgeCorrector):
    def reset(self):
        super().reset()
        self.deep=0.
    def step(self,state,tgt,cmd,u,A):
        out,diag=super().step(state,tgt,cmd,u,A)
        k=u-A
        prior=self.deep
        if k==4 and not self._frozen and diag['reason'] in ('deadband','feedback'):
            height=diag['tip_mm'][2]-float(tgt[2])*1000
            if np.linalg.norm(self._correction[:2])>=10. and height>8.:
                self.deep=max(0.,min(2.8,height-8.,DOWN_LIMIT+self._correction[2]))
        profile=prior+RAMP[:,0]*(self.deep-prior)
        out[:,-5]-=.001*profile
        diag['added_depth_mm']=self.deep
        diag['correction_mm'][2]-=self.deep
        for i,v in enumerate(profile):diag['profile_mm'][i][2]-=float(v)
        return out,diag

def rollout(env,policy,out,j):
    assert not j['order'] and j['stage']=='ready'
    # One single-threaded rollout per process. Switch only the feedback module.
    saved=trial56.EdgeCorrector
    try:
        if j['variant']=='depth':trial56.EdgeCorrector=DepthCheck
        trial56.rollout(env,policy,out,j)
    finally:
        trial56.EdgeCorrector=saved
