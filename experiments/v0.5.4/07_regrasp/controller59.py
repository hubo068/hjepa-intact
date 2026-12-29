"""Causal independent grip checks and a single common recovery per target.

This controller has no access to physics labels. It sees the three cameras,
measured arms, previous commands and the same task clock as controller58.
"""
import numpy as np
from clearance58 import Controller as Clear
from timing58 import tcp,attitude
from retry59 import Retry
from verifygrip59 import Grip59

def perturb(cmd,u,case):
    if case=='miss' and 11<=u<=19:cmd[:,6]=4.5
    if case=='slip' and 18<=u<=20:cmd[:,6]=4.5
    if case=='dip' and 18<=u<=22:
        h=(u-18)*5+np.arange(1,6)
        cmd[:,2]-=.054*(.5-.5*np.cos(np.pi*np.minimum(h/12,1.)))
    return cmd

def assist(cmd,last,lock,u,mode):
    if mode=='free':return cmd
    if mode not in ('gentle','steady','tight','loose','smooth','still','deep','square'):
        raise ValueError(mode)
    if u==11:
        v=last[3:6].copy()
        if mode=='square':
            v[0]=0.
            v[2]=np.rint(v[2]/(np.pi/2))*np.pi/2
        lock['angles']=v
    if u==14:lock['start']=tcp(last)
    t=(u-10)*5+np.arange(1,6)
    if mode in ('still','gentle','square') and u>=11:
        cmd=attitude(cmd,lock['angles'])
    if mode in ('gentle','smooth') and u>=14:
        w=np.clip((t-20)/28,0,1)
        x=np.tile(lock['start'],(5,1))
        x[:,2]+=.065*w*w*(3-2*w)
        cmd[:,:3]+=x-tcp(cmd)
    if mode in ('steady','loose','gentle','tight'):
        cmd[t>=14,6]={'steady':1.88,'tight':1.53,'loose':2.06,'gentle':1.84}[mode]
    if mode=='deep':cmd[:,2]-=.003*np.minimum(np.clip(t/5,0,1),np.clip((40-t)/20,0,1))
    return cmd

class Controller(Clear):
    def __init__(self,d,j,home,dt,gpu):
        super().__init__(d,j,home,dt,gpu)
        self.sensors=[[Grip59(int(c!=1),c) for c in range(3)] for _ in home]
        self.trials=[[None]*3 for _ in home]
        self.locks=[[{} for c in range(3)] for _ in home]

    def act(self,q,frames,last):
        out,records=super().act(q,frames,last)
        for i,(s,ims,_) in enumerate(frames):
            log=records[i]
            log.update(checks=[],adjust=[],retries=[])
            for c in range(3):
                p=q-self.anchors[i][c];u=p-4
                a=int(c!=1);sl=slice(a*7,a*7+7)
                if u<0 or (c==0 and q>=60):continue
                r=self.trials[i][c]
                plan=self.parts[i][c]
                if r is None and u<=32:
                    obs=self.sensors[i][c].step(u,s,ims)
                    eligible=bool(20<=u<=32 and 0 in plan.goal and obs['recover'])
                    run=bool(eligible and self.j['recover'])
                    log['checks'].append(dict(c=c,u=u,eligible=eligible,trigger=run,**obs))
                    if run:
                        r=Retry(q,u,c,last[i,sl],self.home[i,sl],plan.goal[0],obs['label'])
                        self.trials[i][c]=r
                if r is not None:
                    cmd,note=r.act(q,self.history[i],last[i,sl])
                    out[i,:,sl]=cmd
                    log['retries'].append(note)
                    continue
                if 0 not in plan.goal or u>=23:continue
                base=out[i,:,sl].copy()
                mode=self.j['assist'] if c==2 else 'free'
                new=assist(base.copy(),last[i,sl],self.locks[i][c],u,mode)
                case='none'
                if self.j.get('fault') and c!=1:
                    case=('miss','slip','dip')[(i+c+self.j.get('offset',0))%3]
                    new=perturb(new,u,case)
                if not np.array_equal(new,base):
                    log['adjust'].append(dict(c=c,u=u,mode=mode,case=case,before=base.tolist()))
                    out[i,:,sl]=new
        return out,records
