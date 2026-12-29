"""Shared non-privileged scheduling and spatial interfaces. Angles in radians."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import warnings

def starts(mode,dy):
    if mode=='base':return [0,28,56]
    if mode=='even':return [0,30,60]
    if mode!='risk':raise ValueError(mode)
    if any(x is None or not np.isfinite(x) for x in dy):return [0,28,56]
    y,g=[abs(v)<.105 for v in dy]
    if y and not g:return [0,42,60]
    if g and not y:return [0,18,60]
    return [0,28,56]

def tcp(arm):
    arm=np.asarray(arm)
    return arm[...,:3]+Rotation.from_euler('xyz',arm[...,3:6]).apply([.154,0,0])

def attitude(cmd,angles):
    out=cmd.copy()
    out[:,:3]=tcp(cmd)-Rotation.from_euler('xyz',angles).apply([.154,0.,0.])
    out[:,3:6]=angles
    return out

def line(start,end):
    a=np.array([start,end])
    u=np.arange(1,6)/5.
    tip=tcp(a)
    xyz=tip[0]+u[:,None]*(tip[1]-tip[0])
    rot=Slerp([0,1],Rotation.from_euler('xyz',a[:,3:6]))(u)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        packet=np.column_stack([xyz-rot.apply([.154,0,0]),rot.as_euler('xyz'),start[6]+u*(end[6]-start[6])])
    packet[-1]=end
    return packet

def stabilize(cmd,u,lock,option):
    """Keep the close orientation through lift, or stabilize the check-point origin."""
    if option=='free':return cmd
    out=cmd.copy()
    if option in ('rot','both') and u>=14:
        out=attitude(out,lock['angles'])
    if option in ('height','both') and u>=18:
        out[:,2]+=np.maximum(0.,lock['z']-tcp(out)[:,2])
    if option not in ('rot','height','both'):raise ValueError(option)
    return out
