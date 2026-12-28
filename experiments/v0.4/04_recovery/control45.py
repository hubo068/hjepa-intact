"""Feedback and regrasp experiments in the simulated sort_blocks task."""
import numpy as np
from control43 import CrossController
from control44 import profile,target
from contact45 import verdict,tip_status,weak_visible,tip_risk,strong_contact,pulse
from moves43 import grab,place,path
from sort04 import locate,COLORS,interpolate
from speed44 import clearance,steps_for,centers

def tasks(goals,variant):
    y=goals[2,0,1]
    green=int(y<-.25918)
    p,h=goals[:2,0]
    # A left approach with a right-side destination may require a table transfer.
    narrow=abs(p[0]-h[0])<.04 and -.335<p[1]<-.20 and .035<p[1]-h[1]<.087
    if variant=='switch' and narrow:
        return [(1,0,'yellow'),(0,1,'red'),(2,green,'green')]
    if (variant in ('relay','relay2') and narrow) or (variant not in ('direct','alternate','switch') and narrow and p[1]>-.25918):
        return [(0,0,'handoff'),(0,1,'receive'),(2,green,'green'),(1,0,'yellow')]
    return [(0,1,'red'),(2,green,'green'),(1,0,'yellow')]

def attitude(p,a,c,neighbors,leg,variant,retry):
    sign=1 if a else -1
    reach=abs(p[1]-(-.52518 if a else .00682))
    radius=np.hypot(p[0]+.32165,reach)
    alt=variant in ('alternate','relay2')
    if leg=='handoff':return (68,-90) if alt else (52,-60)
    if leg=='receive':return (90,90 if alt else 0)
    if retry:
        if radius>.6:return 43,sign*50
        if radius>.5:return 52,sign*60
        return (60,0) if p[0]>.12 else (68,sign*90)
    if radius>.62:
        return (45,sign*60) if alt or a==0 else (45,sign*40)
    if radius>.565:
        return (45,sign*40) if alt else (45,sign*25)
    if neighbors:
        v=min([q-p for q in neighbors],key=np.linalg.norm)
        if np.linalg.norm(v)<.093:
            if abs(v[0])>abs(v[1]):return (52,0) if alt or c==0 else (52,sign*25)
            if radius>.47:return (52,sign*60) if alt else (55,sign*90)
            return 75,sign*90
    if c==1 and reach>.255:return (52,0) if alt else (60,-90)
    if radius>.47:return (52,0) if alt or c==2 else (60,sign*90)
    if c==2 and reach<.105:return (68,sign*90) if alt else (52,0)
    if c==0 and p[1]<-.42:return 90,105
    return (90,0) if c==1 else (90,sign*90)

class Recovery(CrossController):
    def __init__(self,variant,advisor):
        assert variant in ('geometry','delay','intact','guarded','sensors','direct','alternate','relay','relay2','switch')
        super().__init__()
        self.variant=variant
        self.advisor=advisor
        self.pending=None
        self.legacy=False

    def step(self,images,state):
        self.images=images
        return super().step(images,state)

    def contact(self,phase):
        a,c=self.arm,self.color
        gap=float(self.state[a,6]-self.last[a,6])
        vis=self.wrist[-1][a]
        rule=verdict(phase,gap,vis,c,self.prior)
        # Added after the paired trials. This advisory does not change any commands.
        history=[float(v[a,c]) for v in self.wrist[-4:]]
        if pulse(history,gap):
            self.event('tip_advisory',phase=phase,wrist=history,gap=gap)
        self.prior.append((gap,vis.copy()))
        answer=rule
        if self.variant in ('intact','guarded','sensors') and rule!='wrong_color':
            info=self.advisor.decide(self,phase,gap,vis)
            recover=info['recover']
            if self.variant=='guarded' and recover and strong_contact(gap,rule):
                self.event('retain',phase=phase,gap=gap,score=info['prob'])
                recover=False
            answer=('empty' if phase=='grasp' else 'lost_contact') if recover else 'loaded'
            self.event('decision',phase=phase,rule=rule,**info)
        if phase=='grasp':
            self.event('grasp',gap=gap,vis=vis.tolist(),verdict=answer,heuristic=rule)
        elif answer!='loaded':
            self.event('lost_contact',gap=gap,vis=vis.tolist(),verdict=answer,heuristic=rule,
                       tip_risk=tip_risk(self.prior,c))
        return answer

    def approach(self,seq):
        a=self.arm
        if self.pending is not None:
            b=self.pending
            self.pending=None
            retreat=self.home[b]
            n=steps_for(self.last[b],retreat,30)
            tr=path(self.last[a],seq)
            tr2=interpolate(self.last[b],retreat,n)
            separation=clearance(np.stack([x for _,x in tr[:n]]),tr2) if len(tr)>=n and a!=b else 0.
            if separation>.145 and n<=seq[0][1]+5:
                self.event('overlap',steps=n,separation_mm=1000*separation)
                for j in range(0,len(tr),5):
                    cmd=np.tile(self.last,(5,1,1))
                    cmd[:,a]=[x for _,x in tr[j:j+5]]
                    if j<n:cmd[:,b]=tr2[j:j+5]
                    self.last=cmd[-1].copy()
                    yield tr[j][0],cmd.reshape(5,14)
                return
            self.arm=b
            yield from self.move([('retreat',n,retreat)])
            self.arm=a
        yield from self.move(seq)

    def retreat(self,stage='back',short=False):
        a=self.arm
        home=self.home[a].copy()
        if short:home[0]=-.098
        n=steps_for(self.last[a],home,20 if short else 25)
        yield from self.move([(stage,n,home)])

    def transfer(self,d,relay=False):
        a=self.arm
        stages=place(d,tilt=90 if relay else 65,z=-.203 if relay else -.18,close=self.last[a,6])
        far=abs(self.last[a,1]-d[1])>.29
        n=steps_for(self.last[a],stages[0][2],40 if far else 20)
        seq=profile(stages,[n,5,5,10,5,10])
        # Matched historical stress profile only: previously observed 2.071 mm
        # midpoint correction on the long red carry. No force or pose injection.
        dz=.002071 if self.legacy and self.color==0 and self.attempt==1 and far else 0.
        for j,step in enumerate(self.move(seq[:1])):
            if dz:
                step[1][:,a*7+2]+=dz*np.sin(np.pi*(5*j+np.arange(1,6))/n)**2
                self.last=step[1][-1].reshape(2,7).copy()
            yield step
            if self.contact('carry')!='loaded':return False
        yield from self.move(seq[1:])
        self.event('released',position=self.state[a,:3].tolist())
        return True

    def sequence(self):
        self.last=self.state.copy()
        self.start=self.last.copy()
        self.home=self.last.copy()
        self.home[:,6]=self.open
        warm=np.stack([interpolate(x,y,20) for x,y in zip(self.last,self.home)],1)
        for j in range(0,20,5):
            self.last=warm[j+4].copy()
            yield 'settle',warm[j:j+5].reshape(5,14)
        self.goals=locate(self.det)
        while self.goals is None:
            self.event('hold_for_vision')
            yield from self.wait()
            self.goals=locate(self.det)
        work=tasks(self.goals,self.variant)
        self.event('acquire',goals=self.goals.tolist(),route=work)
        checkpoint=np.array([0.,-.225])
        done=set()
        while work:
            c,a,leg=work.pop(0)
            if c in done:continue
            self.color,self.arm,self.leg=c,a,leg
            if leg=='handoff':self.event('switch_arm',from_arm=1,to_arm=0)
            d=checkpoint if leg=='handoff' else target(self.goals,c,a)
            for retry in range(2):
                self.attempt=retry+1
                if retry or leg=='receive':
                    if retry and self.variant=='delay':
                        self.event('fixed_delay')
                        yield from self.wait()
                    p=None
                    for _ in range(9):
                        p=self.observe(c,checkpoint if leg=='receive' else None)
                        if p is not None:break
                        yield from self.wait()
                    if p is None:
                        self.event('missing')
                        return
                    self.event('reacquired',point=p.tolist(),stability=tip_status(self.det,c))
                    if np.all(abs(p-self.goals[c,1])<[.069,.107]):
                        self.event('already_on_paper')
                        done.add(c)
                        break
                else:
                    p=self.goals[c,0].copy()
                    if done:
                        now=self.observe(c)
                        if now is not None and np.linalg.norm(now-p)<.065:p=now
                if not (-.075<p[0]<.185 and -.56<p[1]<.06):
                    self.event('workspace_reject',point=p.tolist())
                    return
                others=[self.goals[k,0] for k in range(3) if k!=c and k not in done]
                pitch,yaw=attitude(p,a,c,others,leg,self.variant,retry)
                if self.legacy and c==0 and not retry:
                    # Same first-pick posture as the previous controller in the failure probes.
                    pitch,yaw=(90,0) if p[1]<-.42 else (45,25)
                pick=p.copy()
                if pitch<80:pick[0]-=.003
                elif yaw==105:pick[1]+=.004
                elif abs(yaw)==90:pick[1]+=.0015*(1 if a else -1)
                g=grab(pick,pitch,yaw)
                n=steps_for(self.last[a],g[0][2],35 if abs(p[1]-d[1])>.31 else 25)
                if retry:n=steps_for(self.last[a],g[0][2])
                self.event('plan',measured=p.tolist(),pick=pick.tolist(),dest=d.tolist(),pitch=pitch,yaw=yaw)
                seq=profile(g,[n,15,5,10,5,15,5])
                yield from self.approach(seq[:3])
                err=lambda:float(np.linalg.norm(self.last[a,:3]-self.state[a,:3]))
                if err()>.005:yield from self.wait()
                if err()>.007:
                    self.event('out_of_reach',error_mm=err()*1000)
                    yield from self.move([('rise',10,g[0][2])])
                    yield from self.retreat(short=True)
                    yield from self.wait(2)
                    continue
                self.event('aligned',error_mm=1000*err())
                yield from self.move(seq[3:])
                # Shared response to contradictory signals before transport: re-close at this
                # position, never open a visible load just because the jaw residual is low.
                gap=float(self.state[a,6]-self.last[a,6])
                if weak_visible(self.last[a,6],gap,self.wrist[-1][a],c):
                    secure=self.last[a].copy()
                    self.event('secure',gap=gap,previous=float(secure[6]),wrist=float(self.wrist[-1][a,c]))
                    secure[6]=1.90
                    yield from self.move([('secure',10,secure),('verify',10,secure)])
                self.prior=[]
                decision=self.contact('grasp')
                if decision=='wrong_color':
                    obj=int(np.argmax(self.wrist[-1][a]))
                    if any(k==obj and b==a for k,b,_ in work):
                        self.event('redirect',observed=COLORS[obj])
                        self.color,self.leg=obj,COLORS[obj]
                        moved=yield from self.transfer(target(self.goals,obj,a))
                        self.color,self.leg=c,leg
                        if moved:
                            done.add(obj)
                            yield from self.retreat()
                            yield from self.wait(2)
                            continue
                if decision=='loaded':
                    moved=yield from self.transfer(d,leg=='handoff')
                    if moved:
                        if leg!='handoff':done.add(c)
                        break
                if decision in ('wrong_color','uncertain'):
                    down=self.last[a].copy()
                    down[2]-=.042
                    yield from self.move([('return_low',10,down)])
                op=self.last[a].copy()
                op[6]=self.open
                yield from self.move([('reopen',10,op)])
                yield from self.retreat(short=True)
                yield from self.wait(2)
            else:
                self.event('failed_twice')
                return
            nxt=next((k for k in work if k[0] not in done),None)
            if leg=='handoff':
                yield from self.retreat('retreat')
                yield from self.wait(2)
            elif nxt is None:
                yield from self.retreat('retreat')
            elif nxt[1]!=a:self.pending=a
        self.event('end_plan')
