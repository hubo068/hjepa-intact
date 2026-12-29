"""Keep at least ten settling controls after lifting, within the common deadline."""
import numpy as np
from retry59 import (Retry as First,profile,lookup,grab,place,choose_pose,
                     acquire,path,raise_mm,interpolate)

def windows(u):
    if not 20<=u<=32:raise ValueError(u)
    if u<=22:return (70,45,35)
    if u<=27:return (70,25,30)
    if u==28:return (70,25,25)
    if u<=30:return (65,20,25)
    return (55,20,25)

def repick(last,home,c,history,destination,u):
    pickup,carry,back=windows(u)
    b=lookup(history,c)
    if b is None:
        return np.vstack([interpolate(last,home,30),np.tile(home,(120,1))]).reshape(-1,5,7),None
    p=b[:2].copy()
    a=int(c!=1)
    others=[o[:2] for k in range(3) if k!=c and (o:=acquire(history,k)) is not None]
    pitch,yaw=choose_pose(p,a,c,others,'specified','geometry',0,True)
    if pitch<80:p[0]-=.003
    elif yaw==105:p[1]+=.004
    elif abs(yaw)==90:p[1]+=.0015*(1 if a else -1)
    approach,squeeze={70:(20,5),65:(15,5),55:(10,0)}[pickup]
    seq=profile(grab(p,pitch,yaw,close=1.90),[approach,10,0,10,squeeze,15,10])
    seq+=profile(place(destination,close=1.90,z=-.184),[carry,5,0,5,0,5])
    seq+=[('retreat',back-15,home)]
    commands=np.stack([cmd for _,cmd in path(last,[s for s in seq if s[1]])])
    assert commands.shape==(pickup+carry+back,7)
    k=back-10
    if c!=2:commands[-k:,2]+=raise_mm(50*np.arange(1,k+1)/k)*.001
    return commands.reshape(-1,5,7),dict(camera=b.tolist(),tip=p.tolist(),pitch=float(pitch),yaw=float(yaw))

class Retry(First):
    def act(self,q,history,last):
        step=q-self.q
        if step==4:
            self.motion,self.target=repick(last,self.home,self.c,history,self.goal,self.u)
        note=dict(c=self.c,start=self.q,u=self.u,why=self.why,k=step,target=self.target,windows=windows(self.u))
        if step<4:return self.motion[step],note
        if step<4+len(self.motion):return self.motion[step-4],note
        return np.tile(self.home,(5,1)),note
