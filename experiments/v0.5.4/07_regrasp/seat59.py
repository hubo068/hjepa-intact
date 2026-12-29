"""Paired post-loss release diagnostics, never enabled for the main comparison.

The two 25- and 45-control transfers keep the same pickup window, number
of commands and safety bounds. All distances are metres.
"""
import numpy as np
from retryplus59 import Retry,windows
from moves43 import pose
from sort04 import interpolate

def release(motion,goal,home,u,mode):
    assert mode in ('seat','dwell')
    p,m,b=windows(u)
    flat=motion.reshape(-1,7).copy()
    start=flat[p-1]
    g=start[6]
    # Shift part of the final descent into the last portion of the carry.
    # With dwell, reach release height at the end of transfer and settle first.
    end=pose(goal,-.181 if mode=='seat' else -.193,g,65,0)
    down=pose(goal,-.202 if mode=='seat' else -.193,g,65,0)
    loose=down.copy();loose[6]=4.5
    clear=loose.copy();clear[2]=-.145+.154*np.sin(np.deg2rad(65.))
    travel=interpolate(start,end,m)
    lower=interpolate(end,down,5)
    opened=interpolate(down,loose,5)
    # Release and wait for finger opening before the final withdrawal.
    lift=interpolate(loose,clear,5)
    withdraw=interpolate(clear,home,b-15)
    flat[p:]=np.vstack([travel,lower,opened,lift,withdraw])
    return flat.reshape(-1,5,7)

def variant(mode):
    if mode not in ('seat', 'dwell'):
        from settle59 import MODES, variant as earlier
        if mode not in MODES:
            raise ValueError(mode)
        return earlier(mode)
    class Placement(Retry):
        def act(self,q,history,last):
            cmd,meta=super().act(q,history,last)
            if meta['k']==4 and self.target:
                self.motion=release(self.motion,self.goal,self.home,self.u,mode)
            meta['release']=mode
            return cmd,meta
    return Placement
