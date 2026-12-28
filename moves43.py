"""Absolute H gripper reference poses, in metres, radians, and raw jaw units."""
import numpy as np
from sort04 import interpolate

def pose(p,z,g,pitch=90,yaw=0):
    a,b=np.deg2rad([pitch,yaw])
    return np.r_[np.asarray(p)-.154*np.cos(a)*np.array([np.cos(b),np.sin(b)]),
                 z+.154*np.sin(a),0.,a,b,g]

def path(start,steps):
    cmds=[]
    for stage,n,end in steps:
        assert n%5==0
        cmds.extend((stage,x) for x in interpolate(start,end,n))
        start=end
    return cmds

def grab(p,angle,yaw,z=-.216,op=4.5,close=1.90,approach=35):
    def at(h,g): return pose(p,h,g,angle,yaw)
    return [('approach',approach,at(-.158,op)),('descend',15,at(z,op)),('align',10,at(z,op)),
            ('close',10,at(z,close)),('squeeze',10,at(z,close)),('lift',20,at(-.158,close)),
            ('check',5,at(-.158,close))]

def place(d,yaw=0,tilt=65,close=1.9,carry=30,z=-.18,op=4.5):
    def at(h,g):return pose(d,h,g,tilt,yaw)
    return [('carry',carry,at(-.156,close)),('lower',10,at(z,close)),('pause',5,at(z,close)),
            ('open',10,at(z,op)),('free',10,at(z,op)),('clear',10,at(-.152,op))]
