"""Shared simulation-only conversions for training and deploying the archived V0.5 heads."""
import numpy as np
import warnings
from scipy.spatial.transform import Rotation, Slerp

STAGES51={'approach':'approach','descend':'approach','align':'approach',
          'close':'grasp','squeeze':'grasp','secure':'grasp','lift':'lift',
          'check':'lift','carry':'transport','lower':'place','pause':'place',
          'open':'release','free':'release','clear':'retract','retreat':'retract',
          'back':'retract','rise':'retract'}
def stage51(stage):
    return STAGES51.get(stage)

def convert(array,home,inverse=False):
    """Relative rotation is R_world R_home^-1 as in actor43. Jaw units aligned to the
    simulator teacher's open/hold set points. This is an interface convention only."""
    src=np.asarray(array,float)
    assert src.shape[-1]==14
    x=src.reshape(-1,2,7).copy()
    h=np.asarray(home,float).reshape(2,7)
    x[:,:,:3]+=h[:,:3]*(1 if inverse else -1)
    base=Rotation.from_euler('xyz',np.tile(h[:,3:6],(len(x),1)))
    R=Rotation.from_euler('xyz',x[:,:,3:6].reshape(-1,3))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        x[:,:,3:6]=(R*(base if inverse else base.inv())).as_euler('xyz').reshape(-1,2,3)
    u=x[:,:,6]
    # H gripper decreases on closure. 4.5 open and 1.90 held map to 0 and 2.6.
    x[:,:,6]=4.5-u
    return x.reshape(src.shape)

def to_real(world,home):
    return convert(world,home).astype('float32')

def to_world(rel,home):
    return convert(rel,home,True)

def signal51(state,det,wr,tracker):
    det=np.asarray(det,float)
    wr=np.asarray(wr,float)
    pose=np.array(state,float).reshape(2,7)
    pose[:,6]=np.clip(pose[:,6]/2.6,0.,1.)
    return np.r_[det.ravel(),wr.ravel(),tracker.step(pose.ravel(),det,wr)].astype('float32')

def resample51(start,raw):
    """First five 30 Hz command times from the 20 Hz prediction. Continuous H jaw."""
    src=np.vstack((np.asarray(start).reshape(1,14),np.asarray(raw))).reshape(6,2,7)
    t=np.arange(1,6)*2/3
    i=t.astype(int)
    dst=src[i]+(src[i+1]-src[i])*(t-i)[:,None,None]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        for a in range(2):
            dst[:,a,3:6]=Slerp(np.arange(6),Rotation.from_euler('xyz',src[:,a,3:6]))(t).as_euler('xyz')
    return dst.reshape(5,14)
