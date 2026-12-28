"""V0.5 camera controller. No simulator handles or object transforms."""
import numpy as np
from collections import deque
from pathlib import Path
from control45 import Recovery
from control43 import wrist_fraction
from control44 import profile,target
from sort04 import COLORS,locate,detect,interpolate
from speed44 import steps_for
from moves43 import grab
from context50 import Memory,physical_inputs,vector,names
from contact45 import weak_visible,verdict,strong_contact,pulse
from worker45 import predict
from verifier50 import verify
from plan50 import Job,plan,choose_pose,SkillBook

from protocol50 import NAMES as METHODS
from execute50 import command
SKILLS=METHODS[5:]
VERIFY=METHODS[6:]
HEADS={'full':'task','noactor':'noactor','masked':'noactor','headonly':'task'}


class Sort50(Recovery):
    def __init__(self,method,advisor,weights):
        if method not in METHODS:raise ValueError(method)
        super().__init__('geometry',advisor)
        self.method=method
        self.skills=method in SKILLS
        self.verify=method in VERIFY
        self.mode=HEADS.get(method)
        self.head=None
        if self.mode:
            with np.load(Path(weights)/(self.mode+'.npz'),allow_pickle=False) as data:self.head=dict(data)
            assert tuple(self.head['names'])==names(self.mode)
        self.memory=Memory()
        self.book=SkillBook()
        self.queue=deque()
        self.plan_closed=False
        self.frame_bytes=None
        self.sent=None
        self.velocity=np.zeros(8)

    def step(self,images,state):
        self.images=images
        self.events=[]
        self.state=np.asarray(state,float).reshape(2,7)
        self.det.append(detect(images[0]))
        self.wrist.append(np.stack([wrist_fraction(x) for x in images[1:]]))
        self.memory.observe(len(self.det)-1,self.state,self.det[-1],self.wrist[-1],
                            None if len(self.det)==1 else self.last)
        if self.verify:self.recheck()
        try:stage,ref=next(self.logic)
        except StopIteration:
            self.finished=True
            stage,ref='finished',np.tile(self.last.flatten(),(5,1))
        return stage,command(self,stage,ref)

    def contact(self,phase):
        a,c=self.arm,self.color
        gap=float(self.state[a,6]-self.last[a,6])
        vis=self.wrist[-1][a]
        rule=verdict(phase,gap,vis,c,self.prior)
        self.prior.append((gap,vis.copy()))
        if pulse([v[a,c] for v in self.wrist[-4:]],gap):self.event('tip_advisory')
        answer=rule
        if self.head and rule!='wrong_color':
            ctx=self.memory.context(a,c,phase)
            assert abs(ctx['gap']-gap)<1e-7
            base=physical_inputs(self.images,ctx)
            act=None if self.mode=='noactor' else self.advisor.actions(ctx,self.frame_bytes)
            values=vector(self.mode,base,act)
            info=predict(self.head,values)
            info.pop('actor_logit',None)  # V0.4 assumed a fixed 10-feature prefix.
            keep=bool(info['recover'] and strong_contact(gap,rule))
            stop=bool(info['recover'] and not keep)
            self.event('decision',**info,phase=phase,source=self.mode,rule=rule,
                       retain=keep,stop=stop,base=base.tolist(),actors=act,
                       history_q=ctx['q']-1)
            answer=('empty' if phase=='grasp' else 'lost_contact') if stop else 'loaded'
        if phase=='grasp':
            self.event('grasp',gap=gap,vis=vis.tolist(),verdict=answer,heuristic=rule)
        elif answer!='loaded':
            self.event('lost_contact',gap=gap,vis=vis.tolist(),verdict=answer,heuristic=rule)
        return answer

    def validation(self,job):
        return verify(self.det,job.color,job.goal(self.goals))

    def accept(self,job,source):
        c=job.color
        if job.leg=='handoff':return
        if not self.verify:
            self.book.completed.add(c)
            self.event('assumed_done',item=c,source=source)
            return
        # Final free + clear has at least 3 post-open samples. Continue verification
        # while retreating or beginning another job if the wrist occludes the view.
        self.book.pending[c]=job
        self.recheck()

    def recheck(self):
        for c,job in list(self.book.pending.items()):
            result=self.validation(job)
            status=result['status']
            self.event('verification',item=c,goal=job.goal(self.goals).tolist(),**result)
            if status=='unknown':continue
            del self.book.pending[c]
            if status=='confirmed':
                self.book.completed.add(c)
            elif c not in self.book.corrections:
                self.book.corrections.add(c)
                self.queue.appendleft(Job(c,job.arm,COLORS[c],True))
                self.event('requeue',item=c,point=result['block_xy'])

    def enter(self,name):
        if self.skills:self.book.enter(self,name)

    def relocalize(self,job,retry):
        c=job.color
        if retry or job.leg=='receive' or job.correction:
            near=np.array([0.,-.225]) if job.leg=='receive' else None
            self.enter('relocate')
            for _ in range(9):
                p=self.observe(c,near)
                if p is not None:
                    self.event('reacquired',point=p.tolist())
                    return p
                yield from self.wait()
            self.event('missing')
            return None
        p=self.goals[c,0].copy()
        if self.processed:
            now=self.observe(c)
            if now is not None:
                if np.linalg.norm(now-p)<.065:p=now
                elif self.skills and -.075<now[0]<.185 and -.56<now[1]<.06:
                    self.event('update_target',old=p.tolist(),new=now.tolist())
                    p=now
        return p

    def pick(self,job,p,retry):
        c,a=job.color,job.arm
        others=[self.goals[k,0] for k in range(3) if k!=c and k not in self.processed]
        pitch,yaw=choose_pose(p,a,c,others,job.leg,self.variant,retry,self.skills)
        pick=p.copy()
        if pitch<80:pick[0]-=.003
        elif yaw==105:pick[1]+=.004
        elif abs(yaw)==90:pick[1]+=.0015*(1 if a else -1)
        g=grab(pick,pitch,yaw)
        d=job.goal(self.goals)
        n=steps_for(self.last[a],g[0][2],35 if abs(p[1]-d[1])>.31 else 25)
        if retry:n=steps_for(self.last[a],g[0][2])
        self.enter('approach')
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
            return 'unreachable'
        self.event('aligned',error_mm=err()*1000)
        self.enter('grasp_lift')
        yield from self.move(seq[3:])
        gap=float(self.state[a,6]-self.last[a,6])
        if weak_visible(self.last[a,6],gap,self.wrist[-1][a],c):
            secure=self.last[a].copy()
            self.event('secure',gap=gap,previous=float(secure[6]),wrist=float(self.wrist[-1][a,c]))
            secure[6]=1.90
            yield from self.move([('secure',10,secure),('verify',10,secure)])
        self.prior=[]
        return self.contact('grasp')

    def deliver(self,job):
        self.enter('transfer')
        moved=yield from self.transfer(job.goal(self.goals),job.leg=='handoff')
        if moved and job.leg!='handoff':
            self.processed.add(job.color)
            self.enter('verify' if self.verify else 'placed')
            self.accept(job,'released')
        return moved

    def recover(self,decision):
        self.enter('recover')
        a=self.arm
        if decision in ('wrong_color','uncertain'):
            down=self.last[a].copy()
            down[2]-=.042
            yield from self.move([('return_low',10,down)])
        op=self.last[a].copy()
        op[6]=self.open
        yield from self.move([('reopen',10,op)])
        yield from self.retreat(short=True)
        yield from self.wait(2)

    def sequence(self):
        self.last=self.state.copy()
        self.start=self.state.copy()
        self.home=self.state.copy()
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
        self.processed=set()
        self.queue.extend(plan(self.goals,self.skills))
        self.event('acquire',goals=self.goals.tolist(),route=[j.describe() for j in self.queue])
        while self.queue or self.book.pending:
            if not self.queue:
                self.enter('verify')
                yield from self.wait()
                continue
            job=self.queue.popleft()
            c,a,leg=job.color,job.arm,job.leg
            if c in self.book.completed or (c in self.processed and not job.correction):continue
            self.color,self.arm,self.leg=c,a,leg
            if job.correction:self.processed.discard(c)
            if leg=='handoff':self.event('switch_arm',from_arm=1,to_arm=0)
            if self.skills:self.event('dispatch',job=job.describe())
            for retry in range(2):
                self.attempt=retry+1
                p=yield from self.relocalize(job,retry)
                if p is None:return
                if (retry or leg=='receive' or job.correction) and np.all(abs(p-self.goals[c,1])<[.069,.107]):
                    self.event('already_on_paper')
                    self.processed.add(c)
                    self.accept(job,'reacquired')
                    break
                if not (-.075<p[0]<.185 and -.56<p[1]<.06):
                    self.event('workspace_reject',point=p.tolist())
                    return
                decision=yield from self.pick(job,p,retry)
                if decision=='unreachable':continue
                if decision=='wrong_color':
                    obj=int(np.argmax(self.wrist[-1][a]))
                    alt=next((x for x in self.queue if x.color==obj and x.arm==a and x.leg!='handoff'),None)
                    if alt:
                        self.event('redirect',observed=COLORS[obj])
                        self.color,self.leg=obj,COLORS[obj]
                        moved=yield from self.deliver(alt)
                        self.color,self.leg=c,leg
                        if moved:
                            yield from self.retreat()
                            yield from self.wait(2)
                            continue
                if decision=='loaded':
                    if (yield from self.deliver(job)):break
                yield from self.recover(decision)
            else:
                self.event('failed_twice')
                return
            nxt=next((j for j in self.queue if j.color not in self.processed or j.correction),None)
            if leg=='handoff':
                yield from self.retreat('retreat')
                yield from self.wait(2)
            elif nxt is None:yield from self.retreat('retreat')
            elif nxt.arm!=a:self.pending=a
        self.plan_closed=len(self.book.completed)==3
        self.event('end_plan',verified=self.verify and self.plan_closed)
