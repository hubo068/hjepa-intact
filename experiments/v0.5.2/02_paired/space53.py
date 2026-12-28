"""V0.5.2 paired pickup task space. All coordinates from calibrated camera and
robot proprioception at inference. No geometric paths or simulator object state.
"""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from score51 import _tcp
NEUTRAL=np.array([.09,-.26,-.22])
SCALE=np.asarray([.10,.16,.085])
FEATURES=24+7+3+3+3+1+2

def tools(arm):
    p=np.asarray(arm,float)
    a=p.reshape(-1,7)
    return np.column_stack([_tcp(a),Rotation.from_euler('xyz',a[:,3:6]).as_rotvec(),(4.5-a[:,6])/2.6]).reshape(p.shape)

def action_label(actions,target,absolute=False):
    """Encode five consecutive right-hand commands at the 30 Hz physical rate."""
    p=tools(actions[...,7:])
    c=NEUTRAL if absolute else np.asarray(target)[...,None,:]
    p[...,:3]=(p[...,:3]-c)/SCALE
    return p.astype('float32')

def decode(out,target,absolute=False):
    r=np.asarray(out,dtype=float)
    v=r.reshape(-1,7)
    xyz=r[...,:3]*SCALE+(NEUTRAL if absolute else np.asarray(target)[...,None,:])
    rot=Rotation.from_rotvec(v[:,3:6])
    pos=xyz.reshape(-1,3)-rot.apply([.154,0.,0.])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        return np.column_stack([pos,rot.as_euler('xyz'),4.5-v[:,6]*2.6]).reshape(r.shape)

def features(q,color,target,state):
    ii=np.asarray(q).reshape(-1).astype(int)-4
    c=np.asarray(color).reshape(-1)
    if not (np.all(np.isin(c,[0,2])) and np.all((ii>=0)&(ii<24))):raise ValueError('invalid packet')
    t=np.asarray(target,float).reshape(-1,3)
    v=tools(np.asarray(state,float).reshape(-1,14)[:,7:])
    phase=np.searchsorted([8,11,12,14,15,19],ii,side='right')
    # All methods see exactly the same task features, even absolute action models.
    return np.column_stack([np.eye(24)[ii]*4.,np.eye(7)[phase]*2.,(t-NEUTRAL)/[.05,.18,.04]*2,
                  (v[:,:3]-t)/[.19,.37,.25],v[:,3:6]*.35,v[:,6]*.5,np.eye(2)[(c//2).astype(int)]]).astype('float32')

def guard(cmd,measured,target,latched):
    """Experimental rule, kept separate from the learned controller.
    If a close command arrives before physical alignment, hold the jaw open.
    Once a real closure is observed after alignment, protect against reopening.
    No reference pose or correction is injected.
    """
    a=cmd.copy()
    p=tools(measured[7:])
    dist=float(np.linalg.norm(p[:3]-target))
    if not latched and dist<=.024 and measured[13]<=2.45:latched=True
    if latched:a[:,13]=np.minimum(a[:,13],2.05)
    elif dist>.024:a[:,13]=4.5
    return a,latched,dist,int(np.sum(np.abs(a[:,13]-cmd[:,13])>1e-6))
