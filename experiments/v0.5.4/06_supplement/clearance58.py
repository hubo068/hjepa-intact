"""Development follow-up: leave pickup times fixed; clear the neighbouring lift.
The released hand rises first and crosses above the other hand before stowing.
"""
import numpy as np
from controller58 import Controller as Standard

def raise_mm(steps):
    # 20 steps up, 15 crossing, 15 down. Original clear and retreat take 50 steps.
    steps=np.asarray(steps)
    ramp=np.clip(np.minimum(steps/20.,(50-steps)/15.),0.,1.)
    return 115.*np.sin(np.pi*.5*ramp)**2

class Controller(Standard):
    def act(self,q,frames,last):
        out,logs=super().act(q,frames,last)
        assert self.j['time']=='base' and self.j['fix']=='both'
        for i,meta in enumerate(logs):
            for r in meta['active']:
                if r['c']==2 or r['stage'] not in ('clear','retreat'):continue
                p=r['u']+4
                assert 43<=p<53
                dz=raise_mm((p-43)*5+np.arange(1,6))
                col=r['a']*7+2
                r['pre_clearance_z']=out[i,:,col].tolist()
                r['rise_mm']=dz.tolist()
                out[i,:,col]+=dz*.001
        return out,logs
