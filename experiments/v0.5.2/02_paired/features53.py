"""One observed condition stream for V0.5.2 paired simulation data and deployment.
Target = median visual ground-plane estimate locked at the start of the pick.
State/anchor use the original training convention. Both interpreters of the
close/open thresholds use a dimensionless fraction of travel.
"""
import numpy as np
from bridge51 import to_real,signal51,stage51
from phase04 import PhaseTracker,CLOSE,OPEN
from condition51 import Stream
from scene04 import wrist
from sort04 import backproject

def acquire(history,c):
    pts=[backproject(np.asarray(det)[c,0,:2],-.220) for det in history[-3:] if det[c,0,2]>=.45]
    return np.r_[np.median(pts,axis=0),-.220].astype(np.float32) if pts else None

class Stream53:
    def __init__(self,norm):
        self.stream=Stream(norm)
        self.tracker=PhaseTracker()
        self.det=[]
        self.home=None
        self.locked=None
        self.target=None
    def read(self,q,state,ims,det,stage,color):
        if q!=len(self.det) or color not in (0,2):raise ValueError('clock or target invalid')
        if self.home is None:self.home=np.array(state,float).copy()
        self.det.append(np.asarray(det,float))
        if q==4:
            self.target=acquire(self.det,color)
            self.locked=color
        if q>=4 and self.locked!=color:raise ValueError('colour changed during a pickup')
        obs=to_real(state,self.home)
        wr=np.stack([wrist(img) for img in ims[1:]])
        sig=signal51(obs,det,wr,self.tracker)
        k=stage51(stage)
        row=self.stream.step(obs,sig,q/6.,**(dict(arm=1,color=color,skill=k) if k else {}))
        if q>=4:
            if not k:raise ValueError(stage)
            x=row['x']
            a=np.float32(np.clip(float(obs[13])/2.6,0.,1.))
            x[121]=a
            x[122:125]=0.
            x[122+(1 if a>=CLOSE else 0 if a<=OPEN else 2)]=1.
        return dict(**row,target=self.target)
