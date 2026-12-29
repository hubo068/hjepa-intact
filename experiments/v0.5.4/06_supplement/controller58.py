"""RGB scheduling and controlled pickup sources. V0.5.4 supplementary sort_blocks."""
import os
import numpy as np
from study51 import save
from block57 import Controller as Pickup
from trial55 import Client55,relocalize,input_row
from features53 import acquire
from sort04 import detect,backproject
from timing58 import line,starts,tcp,stabilize
from verifier50 import verify

class Worker(Client55):
    program='worker58.py'

def paper(h,c):
    p=[backproject(row[c,1,:2],-.233) for row in h[-3:] if row[c,1,2]>=.65]
    return np.median(p,0) if len(p)>=2 else None

class Controller:
    def __init__(self,d,j,home,dt,gpu):
        self.j=j;self.home=home
        self.n=n=len(home)
        self.method=j['source']
        self.history=[[] for _ in range(n)]
        self.child=None
        self.parts=[]
        # Independent one-slot V054 planners allow different RGB schedules per scene.
        for i in range(n):
            parts=[]
            for c in range(3):
                pick=Pickup(d,dict(colors=[c],arms=[int(c!=1)],A=7,net=False),home[i:i+1],dt,gpu)
                pick.lock={}
                parts.append(pick)
            self.parts.append(parts)
        if self.method!='Geo':
            os.environ['SOURCE58']=self.method
            self.child=Worker(gpu,d)
            save(d/'model.json',dict(source=self.method,sha=self.child.sha))
        self.anchors=[[0,28,56] for _ in home]
        self.d=d

    def close(self):
        if self.child:self.child.close()

    def act(self,q,frames,last):
        out=np.tile(last[:,None,:],(1,5,1))
        logs=[dict(active=[],decisions=[]) for _ in frames]
        entries=[];items=[]
        for i,(s,ims,vs) in enumerate(frames):
            det=detect(ims[0])
            hist=self.history[i];hist.append(det)
            if q==4:
                papers=[paper(hist,k) for k in range(3)]
                dy=[]
                for c in (1,2):
                    b=acquire(hist,c);p=papers[c-1]
                    dy.append(None if b is None or p is None else float(b[1]-p[1]))
                self.anchors[i]=starts(self.j['time'],dy)
                logs[i].update(dy=dy,anchors=self.anchors[i])
                for c,pick in enumerate(self.parts[i]):
                    pick.paper_memory=[papers[c]];pick.recent=[hist]
            for c,pick in enumerate(self.parts[i]):
                a=int(c!=1);p=q-self.anchors[i][c];u=p-4
                if p>=45 and q%2==0 and 0 in pick.goal:
                    value=verify(np.array(hist[-3:]),c,pick.goal[0])
                    logs[i]['decisions'].append(dict(c=c,status=value['status'],reason=value['reason']))
                if not 0<=p<58:continue
                # Use the existing planner only for visual targets, geometric reference,
                # and post-pick transport. The learned packet never receives this reference.
                plan,rows=pick.act(p,[frames[i]],last[i:i+1])
                r=rows[0];r.pop('det',None)
                r.update(u=u);logs[i]['active'].append(r)
                if a and u<23:
                    data=pick.track[0].read(p,s,ims,det,'settle' if u<0 else pick.stages[u],c)
                if u<0:continue
                if not a or u>=23 or 0 not in pick.goal:
                    out[i,:,a*7:a*7+7]=plan[0,:,a*7:a*7+7]
                    continue
                if u in (3,7):
                    fresh=relocalize(pick.track[0],c,u,7,pick.target[0],False)
                    r['relocalized']=bool(fresh is not None)
                    if fresh is not None:pick.target[0]=fresh
                ref=plan[0,:,7:].copy()
                ref[:,:3]+=pick.target[0]-pick.base[0]
                target=pick.target[0]
                r['pick']=target.tolist()
                r.update(use_intact=self.method in ('Head','Full'),origin=tcp(s[7:]).tolist() if u>=18 else target.tolist())
                entries.append((i,r,pick,u,ref,s))
                if self.child:
                    inp=input_row(p,u,7,0,c,s,data,pick.base[0],target,1)
                    items.append(dict(**inp,rgb=vs))
        if q==4:save(self.d/'starts.json',self.anchors)
        pred=self.child.batch(items) if items else None
        for k,(i,r,pick,u,ref,s) in enumerate(entries):
            cmd=ref
            if pred is not None:
                r['normalized']=pred['raw'][k]
                cmd=np.asarray(pred['arm_cmd'][k],float)
                if self.method=='End':
                    r['endpoint']=cmd.tolist()
                    cmd=line(last[i,7:],cmd)
            r['raw']=cmd.tolist()
            aligned,details=pick.ed[0].step(s,pick.target[0],cmd,u,7)
            r['edge']=details
            r['after_edge']=aligned.tolist()
            if not self.j['edge']:aligned=cmd
            if u==14:pick.lock['angles']=last[i,10:13].copy()
            if u==18:pick.lock['z']=float(tcp(last[i,7:])[2])
            out[i,:,7:]=stabilize(aligned,u,pick.lock,self.j['fix'])
        return out,logs
