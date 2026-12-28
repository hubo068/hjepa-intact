"""Follow-up for post-slip timing. Only applies AFTER a feedback-triggered green grasp loss."""
import numpy as np
from scipy.spatial.transform import Rotation
from control44 import Adaptive
from moves43 import path
from sort04 import interpolate

class FixedDelay(Adaptive):
    """No actor inference, fixed one-packet observation, zero X shift."""
    def __init__(self,legacy=False):
        super().__init__('recovery',None,legacy=legacy)

    def ask(self,kind,goal):
        assert kind=='recovery'
        self.event('fixed_delay',steps=5)
        return dict(decision='wait',retry_dx=0.)

def centers(ee):
    return ee[:,:3]+Rotation.from_euler('xyz',ee[:,3:6]).apply([.154,0.,0.])

def clearance(left,right):
    # Use the minimum across base/base, base/pad, pad/base, pad/pad. Not a whole-link check.
    return min(float(np.linalg.norm(x-y,axis=1).min()) for x in (left[:,:3],centers(left))
               for y in (right[:,:3],centers(right)))

def steps_for(start,end,minimum=20):
    delta=max(abs(start[:3]-end[:3]))
    return max(minimum,5*int(np.ceil(delta*np.pi/.210)))

class Faster(Adaptive):
    slipped=False
    deferred=False
    def event(self,kind,**kw):
        if kind=='lost_contact' and self.leg=='green' and self.arm==1:
            self.slipped=True
        super().event(kind,**kw)

    def move(self,seq):
        first=seq[0][0]
        if self.slipped and self.leg=='green' and self.arm==1:
            if first=='reopen':
                # The nominal clearance retreat is feasible from high carry poses only.
                high=centers(self.last[1:2])[0,2]>-.175
                if high:
                    away=self.home[1].copy()
                    away[0]=-.098
                    n=steps_for(self.last[1],away)
                    tr=interpolate(self.last[1],away,n)
                    tr[:10,-1]=interpolate(self.last[1],away,10)[:,-1]
                    tr[10:,-1]=away[-1]
                    self.event('short_back',steps=n)
                    for j in range(0,n,5):
                        cmd=np.tile(self.last,(5,1,1))
                        cmd[:,1]=tr[j:j+5]
                        self.last=cmd[-1].copy()
                        yield 'back',cmd.reshape(5,14)
                    return
            if first=='approach':
                n=steps_for(self.last[1],seq[0][2])
                seq=[('approach',n,seq[0][2])]+seq[1:]
            if first=='retreat':
                self.deferred=True
                return
        if self.deferred:
            self.deferred=False
            if first=='approach' and self.arm==0:
                prefix=np.stack([v for _,v in path(self.last[0],seq)])
                home=self.home[1]
                n=steps_for(self.last[1],home,30)
                right=interpolate(self.last[1],home,n)
                separation=clearance(prefix[:n],right) if len(prefix)>=n else 0.
                if separation>.145 and n<=seq[0][1]+5:
                    self.event('overlap',steps=n,min_reference_separation_mm=1000*separation)
                    for j in range(0,len(prefix),5):
                        cmd=np.tile(self.last,(5,1,1))
                        cmd[:,0]=prefix[j:j+5]
                        if j<n:cmd[:,1]=right[j:j+5]
                        self.last=cmd[-1].copy()
                        yield seq[0][0] if j<seq[0][1] else ('descend' if j<seq[0][1]+seq[1][1] else 'align'),cmd.reshape(5,14)
                    return
            old=self.arm
            self.arm=1
            yield from super().move([('retreat',30,self.home[1])])
            self.arm=old
        yield from super().move(seq)
