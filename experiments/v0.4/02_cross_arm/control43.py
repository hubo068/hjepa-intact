"""Visual sort_blocks controller. No privileged state, no simulation imports."""
import numpy as np
import cv2
from moves43 import grab,place,path,pose
from sort04 import detect,locate,backproject,COLORS,BLOCK

def wrist_fraction(rgb):
    h,w=rgb.shape[:2]
    patch=rgb[int(.80*h):int(.961*h),int(.342*w):int(.646*w)]
    hue,s,v=cv2.split(cv2.cvtColor(patch,cv2.COLOR_RGB2HSV))
    mask=(s>90)&(v>20)
    return np.array([np.mean(mask&band) for band in ((hue<=15)|(hue>=165),(hue>=20)&(hue<42),(hue>=42)&(hue<=68))])

def feedback(gap,vis,c):
    # At least 25 steps since full closure. This proxy is specific to the simulated H jaw.
    if gap<.00042: return 'empty'
    if gap<.0006 and vis[c]<.40: return 'uncertain'
    if np.max(vis)>.70 and np.argmax(vis)!=c and vis[c]<.08: return 'wrong_color'
    return 'loaded'

class CrossController:
    def __init__(self,mode='tilt',miss=False,targets=None):
        self.mode=mode
        self.miss=miss
        self.det=[]
        self.wrist=[]
        self.logic=self.sequence()
        self.events=[]
        self.arm=0
        self.color=0
        self.leg=''
        self.attempt=0
        self.finished=False
        self.open=4.5
        self.targets=targets or {}

    def event(self,kind,**kwargs):
        self.events.append(dict(kind=kind,color=COLORS[self.color],arm=self.arm,leg=self.leg,attempt=self.attempt,**kwargs))

    def step(self,images,state):
        self.events=[]
        self.state=np.asarray(state,dtype=float).reshape(2,7)
        self.det.append(detect(images[0]))
        self.wrist.append(np.stack([wrist_fraction(x) for x in images[1:]]))
        try:
            stage,cmd=next(self.logic)
        except StopIteration:
            self.finished=True
            stage,cmd='finished',np.tile(self.last.flatten(),(5,1))
        return stage,cmd

    def move(self,seq):
        track=path(self.last[self.arm],seq)
        for i in range(0,len(track),5):
            packet=np.tile(self.last,(5,1,1))
            packet[:,self.arm]=np.stack([x[1] for x in track[i:i+5]])
            self.last=packet[-1].copy()
            yield track[i][0],packet.reshape(5,14)

    def wait(self,n=1):
        for _ in range(n):yield 'observe',np.tile(self.last.flatten(),(5,1))

    def observe(self,c,near=None):
        raw=np.stack(self.det[-3:])[:,c,BLOCK]
        keep=raw[raw[:,2]>=.45,:2]
        if len(keep)<2:return None
        med=np.median(keep,axis=0)
        if np.max(np.linalg.norm((keep-med)*[1280,720],axis=1))>9:return None
        p=backproject(med,-.22)
        if not (-.08<p[0]<.27 and -.57<p[1]<.07):return None
        if near is not None and np.linalg.norm(p-near)>.07:return None
        return p

    def sequence(self):
        self.last=self.state.copy()
        self.home=self.last.copy()
        self.home[:,6]=self.open
        warm=[path(x,[('settle',20,y)]) for x,y in zip(self.last,self.home)]
        for i in range(0,20,5):
            cmd=np.stack([np.r_[warm[0][j][1],warm[1][j][1]] for j in range(i,i+5)])
            self.last=cmd[-1].reshape(2,7).copy()
            yield 'settle',cmd
        self.goals=locate(self.det)
        while self.goals is None:
            yield from self.wait()
            self.goals=locate(self.det)
        self.event('acquire',goals=self.goals.tolist())
        # Remove the two outer blocks before reaching across the work surface.
        fast=self.mode in ('fastrelay','fastmiss','fast','boundedrelay')
        relay=self.mode in ('relay','fastrelay','boundedrelay')
        cross=self.goals[1,0,1]<-.31
        tasks=[(0,1,'red'),(2,1,'green')]
        if relay and cross: tasks.append((1,1,'handoff'))
        tasks.append((1,0,'receive' if relay and cross else 'yellow'))
        mid=np.array([.0,-.25918])
        for i,(c,a,leg) in enumerate(tasks):
            self.color,self.arm,self.leg=c,a,leg
            d=self.goals[c,1].copy()
            d[0]-=.033
            if c==2: d[1]-=.052
            if leg=='handoff':d=mid
            for retry in range(2):
                self.attempt=retry+1
                p=self.goals[c,0].copy()
                if retry or leg=='receive':
                    for _ in range(6):
                        p=self.observe(c,mid if leg=='receive' else None)
                        if p is not None:break
                        yield from self.wait()
                    if p is None:
                        self.event('missing')
                        return
                elif i:
                    q=self.observe(c)
                    if q is not None and np.linalg.norm(q-p)<.04:p=q
                if np.all(np.abs(p-d)<[.065,.10]) and leg!='handoff':
                    self.event('already_on_paper',point=p.tolist())
                    break
                if not (-.065<p[0]<.18 and -.55<p[1]<.06):
                    self.event('workspace_reject',point=p.tolist())
                    return
                pitch=90
                yaw=0
                z=-.216
                pick=p.copy()
                if c==0:
                    yaw=105 if p[1]<-.42 else 90
                    pick[1]+=.004 if p[1]<-.42 else .002
                if c==2:
                    yaw=90
                    pick[1]+=.0015
                if leg=='yellow' and cross:
                    pitch=52
                    pick[0]-=.003
                if leg=='handoff':yaw=15
                injected=self.miss and i==0 and retry==0
                if injected:pick[0]-=.080
                if not retry and leg in self.targets:
                    # Paired ablation shares only the initial RGB planner's XY goals.
                    # Reacquisition after a failure always uses the current view.
                    target=self.targets[leg]
                    if max(np.linalg.norm(pick-target['pick']),np.linalg.norm(d-target['dest']))<.015:
                        pick=np.array(target['pick'])
                        d=np.array(target['dest'])
                    else:
                        self.event('target_mismatch')
                self.event('plan',measured=p.tolist(),pick=pick.tolist(),dest=d.tolist(),pitch=pitch,yaw=yaw,inject=injected)
                short=relay
                steps=grab(pick,pitch,yaw,z,self.open,approach=(30 if i==0 or a==0 else 25) if short else (35 if i==0 or a==0 else 25))
                if short:
                    steps[2]=('align',5,steps[2][2])
                    steps[5]=('lift',15,steps[5][2])
                if fast:
                    durations=[35 if leg=='yellow' and cross else 25,15,5,10,5,15,5]
                    steps=[(s,t,x) for (s,_,x),t in zip(steps,durations)]
                yield from self.move(steps[:3])
                def err():return float(np.linalg.norm(self.last[a,:3]-self.state[a,:3]))
                if err()>.005:yield from self.wait()
                if err()>.007:
                    self.event('out_of_reach',error_mm=1000*err())
                    yield from self.move([('abort',35,self.home[a])])
                    return
                self.event('aligned',error_mm=err()*1000)
                yield from self.move(steps[3:])
                gap=float(self.state[a,6]-1.90)
                vis=np.mean(np.stack(self.wrist[-2:])[:,a,:],axis=0)
                verdict=feedback(gap,vis,c)
                self.event('grasp',verdict=verdict,gap=gap,vis=vis.tolist(),lift_error_mm=err()*1000)
                if verdict=='loaded':break
                open_ee=self.last[a].copy()
                open_ee[6]=self.open
                yield from self.move([('reopen',10,open_ee),('back',25 if fast else 30,self.home[a])])
                yield from self.wait(3)
            else:
                self.event('failed_twice')
                return
            if self.events and self.events[-1]['kind']=='already_on_paper':continue
            dur=40 if leg=='yellow' and cross else 25
            if short:dur=25
            stages=place(d,tilt=90 if leg=='handoff' else 65,carry=dur,z=-.203 if leg=='handoff' else -.18,op=self.open)
            if short:
                stages[4]=('free',5,stages[4][2])
            if fast:
                durations=[40 if leg=='yellow' and cross else 20,5,5,10,5,10]
                if self.mode=='boundedrelay' and leg=='receive':durations[0]=25
                stages=[(s,t,x) for (s,_,x),t in zip(stages,durations)]
            yield from self.move(stages)
            self.event('released',position=self.state[a,:3].tolist())
            if i+1==len(tasks) or tasks[i+1][1]!=a:
                yield from self.move([('retreat',30 if short or fast else 35,self.home[a])])
                if leg=='handoff':yield from self.wait(2)
        self.event('end_plan')
