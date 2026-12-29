"""First sort_blocks full single-colour release test with a matched transfer and withdrawal."""
import numpy as np,json,os
from trial55 import (Client55,Stream53,relocalize,input_row,detect,interpolate,CLOCK,_tcp)
from moves43 import place,path,grab
from control44 import profile,grasp_pose,target
from edge56 import EdgeCorrector
from sort04 import backproject
from features53 import acquire
from plan50 import choose_pose

class Controller:
    def __init__(self,d,j,home,dt,gpu):
        self.home=home
        self.n=n=len(home)
        self.colors=j['colors']
        self.arms=j['arms']
        self.net=j.get('net',False)
        self.A=j.get('A',7)
        self.stages=['approach']*self.A+CLOCK[8:]
        norm=json.loads((d.parent.parent/'artifacts/v01/norm.json').read_text())
        self.track=[Stream53(norm) for _ in range(n)]
        self.ed=[EdgeCorrector() for _ in range(n)]
        self.det=[[] for _ in range(n)]
        self.target={};self.base={};self.goal={};self.carry={};self.geo={}
        if self.net:
            os.environ.update(GROUP55='Joint',SD55='601')
            self.child=Client55(gpu,d)
            (d/'model.json').write_text(json.dumps(dict(weights=self.child.sha)))
    def close(self):
        if self.net:self.child.close()
    def act(self,q,readings,last):
        u=q-4;A=self.A;L=len(self.stages)
        out=np.tile(last[:,None,:],(1,5,1));logs=[];items=[];slots=[]
        for i,(s,ims,vs) in enumerate(readings):
            c,a=self.colors[i],self.arms[i];right=self.net and a==1 and c!=1
            det=detect(ims[0]);self.det[i].append(det)
            row=dict(c=c,a=a,det=det.tolist(),stage='settle' if u<0 else 'idle',use_intact=False)
            logs.append(row)
            if right and u<L:
                data=self.track[i].read(q,s,ims,det,'settle' if u<0 else self.stages[u],c)
            if u<0:continue
            if u==0:
                h=self.det[i][-3:]
                pick=acquire(h,c)
                paper=[backproject(z[c,1,:2],-.233) for z in h if z[c,1,2]>=.45]
                if getattr(self,'paper_memory',None) is not None:
                    ref=self.paper_memory[i]
                    # Use the early unoccluded views of stationary destinations. Never cache
                    # a block through the previous grasp, as neighbours can move on contact.
                    if ref is not None:
                        paper=[ref,ref]
                        row['paper_memory']=True
                    if pick is None:
                        candidates=[acquire([d],c) for d in self.recent[i][-7:]]
                        candidates=[x for x in candidates if x is not None]
                        if len(candidates)>=2 and np.linalg.norm(candidates[-2]-candidates[-1])<.012:
                            pick=np.median(candidates[-2:],axis=0)
                            row['recent_reacquire']=True
                if pick is None or len(paper)<2:continue
                goal=np.median(paper,axis=0)
                if not (.005<pick[0]<.18 and -.61<pick[1]<.08 and .165<goal[0]<.30 and -.64<goal[1]<.12):continue
                self.base[i]=pick.copy();self.target[i]=pick.copy()
                goals=np.zeros((3,2,2));goals[c,1]=goal
                self.goal[i]=target(goals,c,a)
                x=pick[:2].astype(float)
                others=[b[:2] for col in range(3) if col!=c and (b:=acquire(h,col)) is not None]
                pitch,yaw=choose_pose(x,a,c,others,'specified','geometry',0,True)
                if pitch<80:x[0]-=.003
                elif yaw==105:x[1]+=.004
                elif abs(yaw)==90:x[1]+=.0015*(1 if a else -1)
                seq=profile(grab(x,pitch,yaw),[A*5,15,5,10,5,20,25])
                self.geo[i]=np.stack([v for _,v in path(last[i,7*a:7*a+7],seq)]).reshape(-1,5,7)
            if i not in self.goal:
                row['stage']='no_target'
                continue
            row.update(pick=self.target[i].tolist(),goal=self.goal[i].tolist())
            sl=slice(a*7,a*7+7)
            if u<L:
                row['stage']=self.stages[u]
                if right:
                    if u in (3,A):
                        fresh=relocalize(self.track[i],c,u,A,self.target[i],False)
                        if fresh is not None:self.target[i]=fresh
                    inp=input_row(q,u,A,0,c,s,data,self.base[i],self.target[i],1)
                    items.append(dict(**inp,rgb=vs));slots.append(i)
                    row['use_intact']=True
                else:out[i,:,sl]=self.geo[i][u]
            else:
                if u==L:
                    st=last[i,sl].copy()
                    seq=place(self.goal[i],close=st[-1],carry=45,z=-.184)
                    seq+=[('retreat',40,self.home[i,sl]),('wait',25,self.home[i,sl])]
                    self.carry[i]=path(st,seq)
                trail=self.carry[i][5*(u-L):5*(u-L+1)]
                if trail:
                    row['stage']=trail[0][0]
                    out[i,:,sl]=np.stack([v for _,v in trail])
        if items:
            pred=self.child.batch(items)
            for ix,i in enumerate(slots):
                cmd=np.array(pred['arm_cmd'][ix])
                out[i,:,7:],logs[i]['edge']=self.ed[i].step(readings[i][0],self.target[i],cmd,u,A)
        return out,logs
