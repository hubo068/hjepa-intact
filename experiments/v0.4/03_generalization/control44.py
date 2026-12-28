"""Camera-only planning. Grasp verification uses proprioception and the two wrist views."""
import numpy as np
from control43 import CrossController,feedback
from moves43 import grab,place,path
from sort04 import COLORS,locate,interpolate

def target(goals,c,a):
    d=goals[c,1].copy()
    d[0]-=.033
    if c==2:d[1]+=.052*(1-2*a)
    return d

def grasp_pose(p,c,a):
    point=p.copy()
    across=abs(point[1]-(-.52518 if a else .0068))
    radius=np.hypot(point[0]+.32165,across)
    pitch,yaw=90,0
    if radius>.47:
        pitch=52 if radius<.59 else 45
        if radius>.565:yaw=(1 if a else -1)*25
        point[0]-=.003
    elif c!=1:
        yaw=105 if a and p[1]<-.42 and c==0 else (90 if a else -90)
        point[1]+=(.004 if yaw==105 else .0015)*(1 if a else -1)
    return point,pitch,yaw

def profile(stages,times):
    assert len(stages)==len(times)
    return [(s,t,x) for (s,_,x),t in zip(stages,times)]

def arc(start,end,n,dz):
    x=interpolate(start,end,n)
    x[:,2]+=dz*np.sin(np.pi*np.arange(1,n+1)/n)**2
    return x

class Adaptive(CrossController):
    def __init__(self,variant,advisor,legacy=False):
        assert variant in ('rules','waypoint','recovery','both')
        super().__init__()
        self.variant,self.advisor=variant,advisor
        self.legacy=legacy

    def step(self,images,state):
        self.images=images
        return super().step(images,state)

    def ask(self,kind,goal):
        answer=self.advisor.suggest(self.images,self.state,self.start,self.arm,kind,self.last[self.arm],goal)
        assert abs(answer['dz'])<=.012 and abs(answer['retry_dx'])<=.004
        self.event('advice',**answer)
        return answer

    def transport(self,steps):
        a=self.arm
        _,n,end=steps[0]
        dz=self.ask('carry',end)['dz'] if self.variant in ('waypoint','both') else 0.
        trajectory=arc(self.last[a],end,n,dz)
        low=0
        for j in range(0,n,5):
            cmd=np.tile(self.last,(5,1,1))
            cmd[:,a]=trajectory[j:j+5]
            self.last=cmd[-1].copy()
            yield 'carry',cmd.reshape(5,14)
            gap=self.state[a,6]-self.last[a,6]
            low=low+1 if gap<.00042 else 0
            if low>=2:
                self.event('lost_contact',gap=float(gap))
                return False
        yield from self.move(steps[1:])
        self.event('released',position=self.state[a,:3].tolist())
        return True

    def sequence(self):
        self.last=self.state.copy()
        self.start=self.last.copy()
        self.home=self.last.copy()
        self.home[:,6]=self.open
        warm=[path(x,[('settle',20,y)]) for x,y in zip(self.last,self.home)]
        for i in range(0,20,5):
            cmd=np.stack([np.r_[warm[0][j][1],warm[1][j][1]] for j in range(i,i+5)])
            self.last=cmd[-1].reshape(2,7).copy()
            yield 'settle',cmd
        self.goals=locate(self.det)
        if self.goals is None:self.event('hold_for_vision')
        while self.goals is None:
            yield from self.wait()
            self.goals=locate(self.det)
        self.event('acquire',goals=self.goals.tolist())
        arms=[1,0,int(self.goals[2,0,1]<-.25918)]
        queue=[0,2,1]
        completed=set()
        recovering=False
        while queue:
            c=queue.pop(0)
            if c in completed:continue
            a=arms[c]
            self.color,self.arm,self.leg=c,a,COLORS[c]
            d=target(self.goals,c,a)
            blocked=None
            for retry in range(2):
                self.attempt=retry+1
                dx=0.
                if retry:
                    recovering=True
                    for pause in range(10):
                        p=self.observe(c)
                        if p is not None:break
                        if pause==0:self.event('hold_for_vision')
                        yield from self.wait()
                    if p is None:
                        self.event('missing')
                        return
                    if self.variant in ('recovery','both'):
                        pt,angle,yaw=grasp_pose(p,c,a)
                        answer=self.ask('recovery',grab(pt,angle,yaw)[0][2])
                        dx=answer['retry_dx']
                        if answer['decision']=='wait':
                            yield from self.wait()
                            p=self.observe(c)
                            if p is None:
                                self.event('missing')
                                return
                    self.event('reacquired',point=p.tolist(),dx=dx)
                else:
                    p=self.goals[c,0].copy()
                    if completed:
                        now=self.observe(c)
                        if now is not None and np.linalg.norm(now-p)<.045:p=now
                if np.all(np.abs(p-self.goals[c,1])<[.06,.09]):
                    self.event('already_on_paper',point=p.tolist())
                    completed.add(c)
                    break
                if not (-.065<p[0]<.18 and -.55<p[1]<.06):
                    self.event('workspace_reject',point=p.tolist())
                    return
                pick,pitch,yaw=grasp_pose(p,c,a)
                if blocked is not None:
                    pick=p.copy()
                    pick[0]-=.003
                    pitch=48 if blocked[0]>60 else 43
                    yaw=(1 if a else -1)*(25 if blocked[1]==0 else 0)
                # Replay the old approach and transfer speeds until first loss.
                # No object position, previous trace or force is injected.
                slow=self.legacy and not retry and c!=1
                if slow:
                    pitch,yaw=90,105 if c==0 and p[1]<-.42 else 90
                    pick=p.copy()
                    pick[1]+=(.004 if yaw==105 else .002) if c==0 else .0015
                elif pitch==90 and c!=1 and not retry:
                    # If there is another block immediately along the jaw axis, pinch across it instead.
                    for k in queue:
                        delta=abs(self.goals[k,0]-p)
                        if k not in completed and delta[0]<.085 and delta[1]<.035 and delta[0]>delta[1]:
                            pick=p.copy()
                            yaw=0
                            break
                pick[0]+=dx
                far=abs(p[1]-d[1])>.29
                self.event('plan',measured=p.tolist(),pick=pick.tolist(),dest=d.tolist(),pitch=pitch,yaw=yaw)
                approach=35 if far else 25
                if recovering and completed and np.max(abs(self.last[a,:2]-pick))<.15 and not far:approach=20
                steps=profile(grab(pick,pitch,yaw),[approach,15,5,10,5,15,5])
                if slow:steps=grab(pick,pitch,yaw,approach=35 if c==0 else 25)
                yield from self.move(steps[:3])
                def err():return float(np.linalg.norm(self.last[a,:3]-self.state[a,:3]))
                if err()>.005:yield from self.wait()
                if err()>.007:
                    self.event('out_of_reach',error_mm=err()*1000)
                    yield from self.move([('abort',35,self.home[a])])
                    if not retry:
                        blocked=pitch,yaw
                        yield from self.wait(2)
                        continue
                    return
                self.event('aligned',error_mm=err()*1000)
                yield from self.move(steps[3:])
                gap=float(self.state[a,6]-self.last[a,6])
                vis=np.mean(np.stack(self.wrist[-2:])[:,a,:],axis=0)
                verdict=feedback(gap,vis,c)
                if verdict=='empty' and vis[c]>.5:
                    # Conflicting signals. Do not release while an object may still be falling.
                    self.event('contact_conflict',gap=gap,vis=vis.tolist())
                    yield from self.wait(2)
                    gap=float(self.state[a,6]-self.last[a,6])
                    vis=np.mean(np.stack(self.wrist[-2:])[:,a,:],axis=0)
                    verdict=feedback(gap,vis,c)
                    if verdict=='empty':self.event('lost_contact',gap=gap)
                obj=int(np.argmax(vis))
                self.event('grasp',verdict=verdict,gap=gap,vis=vis.tolist(),lift_error_mm=err()*1000)
                if verdict=='wrong_color' and obj in queue and arms[obj]==a:
                    self.event('redirect',observed=COLORS[obj])
                    self.color,self.leg=obj,COLORS[obj]
                    dest=target(self.goals,obj,a)
                    ok=yield from self.transport(profile(place(dest),[20,5,5,10,5,10]))
                    self.color,self.leg=c,COLORS[c]
                    if ok:
                        completed.add(obj)
                        yield from self.move([('back',25,self.home[a])])
                        yield from self.wait(3)
                        continue
                if verdict=='loaded':
                    dur=max(20,int(np.ceil(np.max(abs(self.last[a,:2]-(d-[.065,0])))*np.pi/.21))*5)
                    stages=profile(place(d,close=self.last[a,6]),[max(40 if far else 20,dur),5,5,10,5,10])
                    if slow:stages=place(d,carry=25)
                    ok=yield from self.transport(stages)
                    if ok:
                        completed.add(c)
                        break
                if verdict in ('wrong_color','uncertain'):
                    down=self.last[a].copy()
                    down[2]-=.045
                    yield from self.move([('return_low',10,down)])
                op=self.last[a].copy()
                op[6]=self.open
                back=max(25,int(np.ceil(np.max(abs(op[:2]-self.home[a,:2]))*np.pi/.21))*5)
                yield from self.move([('reopen',10,op),('back',back,self.home[a])])
                yield from self.wait(2)
            else:
                self.event('failed_twice')
                return
            nxt=next((k for k in queue if k not in completed),None)
            if nxt is None or arms[nxt]!=a:
                yield from self.move([('retreat',30,self.home[a])])
        self.event('end_plan')
