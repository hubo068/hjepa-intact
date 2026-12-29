"""A single, clock-bounded, RGB re-observation and geometric retry shared by all arms."""
import numpy as np
from timing58 import tcp
from moves43 import path,grab,place
from control44 import profile
from features53 import acquire
from plan50 import choose_pose
from sort04 import interpolate
from clearance58 import raise_mm

def lookup(history,c):
    # Use only detections made after backing off. A single detected silhouette
    # is insufficient if it moved by more than 12 mm between the last two views.
    pts=[acquire([x],c) for x in history[-3:]]
    pts=[x for x in pts if x is not None and .005<x[0]<.235 and -.62<x[1]<.09]
    if len(pts)<2 or np.linalg.norm(pts[-1]-pts[-2])>.012:return None
    return np.mean(pts[-2:],axis=0)

def backoff(start,home):
    raised=start.copy()
    raised[6]=4.5
    raised[2]+=np.clip(-.106-tcp(start)[2],0,.13)
    away=raised.copy()
    away[0]-=.147
    away[1]+=.24*(tcp(home)[1]-tcp(raised)[1])
    return np.vstack([interpolate(start,raised,7),interpolate(raised,away,9),np.tile(away,(4,1))]).reshape(4,5,7)

def windows(u):
    if not 20<=u<=32:raise ValueError(u)
    if u<=22:return (70,45,35)
    if u<=28:return (65,25,30)
    if u<=30:return (60,20,30)
    return (55,20,25)

def repick(start,home,c,history,destination,u):
    pickup,carry,back=windows(u)
    b=lookup(history,c)
    if b is None:
        return np.vstack([interpolate(start,home,30),np.tile(home,(120,1))]).reshape(-1,5,7),None
    p=b[:2].copy()
    a=int(c!=1)
    others=[o[:2] for k in range(3) if k!=c and (o:=acquire(history,k)) is not None]
    pitch,yaw=choose_pose(p,a,c,others,'specified','geometry',0,True)
    if pitch<80:p[0]-=.003
    elif yaw==105:p[1]+=.004
    elif abs(yaw)==90:p[1]+=.0015*(1 if a else -1)
    approach=20 if pickup>60 else 15
    squeeze=0 if pickup==55 else 5
    seq=profile(grab(p,pitch,yaw,close=1.90),[approach,10,0,10,squeeze,15,pickup-approach-35-squeeze])
    seq+=profile(place(destination,close=1.90,z=-.184),[carry,5,0,5,0,5])
    seq+=[('retreat',back-15,home)]
    commands=np.stack([cmd for _,cmd in path(start,[s for s in seq if s[1]])])
    assert commands.shape==(pickup+carry+back,7)
    # Same overhead clearance, time-scaled to the time remaining after release.
    k=back-10
    if c!=2:commands[-k:,2]+=raise_mm(50*np.arange(1,k+1)/k)*.001
    return commands.reshape(-1,5,7),dict(camera=b.tolist(),tip=p.tolist(),pitch=float(pitch),yaw=float(yaw))

class Retry:
    def __init__(self,q,u,c,start,home,goal,why):
        self.u=u
        self.q=q
        self.c=c
        self.goal=goal
        self.home=home
        self.motion=backoff(start,home)
        self.why=why
        self.target=None

    def act(self,q,history,last):
        step=q-self.q
        if step==4:
            self.motion,self.target=repick(last,self.home,self.c,history,self.goal,self.u)
        note=dict(c=self.c,start=self.q,u=self.u,why=self.why,k=step,target=self.target,windows=windows(self.u))
        if step<4:return self.motion[step],note
        if step<4+len(self.motion):return self.motion[step-4],note
        return np.tile(self.home,(5,1)),note
