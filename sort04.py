"""Geometry baseline. Only front RGB and measured arms enter the policy."""
import json
import warnings
from collections import deque
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scene_isaac04 import detect, COLORS, BLOCK, PAPER

OPEN,CLOSE=5.,1.90
VERT=np.pi/2

def backproject(uv,z):
    # Fixed official H head camera, calibrated on the 1280x720 front frame.
    a,b=(uv*np.array([1280.,720.])-[640.,360.])/686.209386
    d=np.array([.57357379-.8191539*b,-a,-.8191539-.57357379*b])
    return np.array([-.23765,-.25918])+(z-.287)*d[:2]/d[2]

def locate(history):
    if len(history)<3: return
    raw=np.stack(history[-3:])
    if raw[:,:,:,2].min()<.45: return
    uv=raw[:,:,:,:2]
    med=np.median(uv,axis=0)
    if np.linalg.norm((uv-med)*[1280,720],axis=-1).max()>9: return
    xy=np.array([[backproject(b,-.22),backproject(p,-.233)] for b,p in med])
    if not ((xy[:,0,0]>.025)&(xy[:,0,0]<.155)&(xy[:,1,0]>.185)&(xy[:,1,0]<.29)).all(): return
    if np.max(np.abs(xy[:,:,1]+.26))>.37: return
    return xy

def interpolate(start,end,n):
    t=.5-.5*np.cos(np.arange(1,n+1)*np.pi/n)
    x=start+(end-start)*t[:,None]
    rot=Rotation.from_euler('xyz',[start[3:6],end[3:6]])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        x[:,3:6]=Slerp([0,1],rot)(t).as_euler('xyz')
    return x

def transfer(arm,color,p,d,across,initial):
    x,y=p
    # Approach from above. In close pairs pinch along X to avoid the neighbour.
    yaw=(1 if arm else -1)*VERT if across else 0.
    z=-.065 if across else -.07
    pick=np.array([x,y,z,0.,VERT,yaw,OPEN])
    def grip(delta,g):
        v=pick.copy()
        v[2]+=delta
        v[6]=g
        return v
    a=np.deg2rad(66.)
    tx,ty=d
    tx-=.03
    if color==2: ty+=(-1 if arm else 1)*.055
    def drop(h,g):
        return np.array([tx-.154*np.cos(a),ty,h+.154*np.sin(a),0.,a,0.,g])
    stages=[('approach',45,grip(.075,OPEN)),('descend',20,pick),('align',10,pick),
            ('close',15,grip(0,CLOSE)),('grip',10,grip(0,CLOSE)),('lift',25,grip(.062,CLOSE)),
            ('carry',35,drop(-.157,CLOSE)),('lower',10,drop(-.18,CLOSE)),
            ('pause',5,drop(-.18,CLOSE)),('release',15,drop(-.18,OPEN)),
            ('wait',15,drop(-.18,OPEN)),('clear',15,drop(-.15,OPEN)),
            ('retreat',45,initial)]
    return stages

class Sort:
    def __init__(self):
        self.queue=deque()
        self.history=[]
        self.active=[]
        self.remaining=set(range(3))
        self.completed=[]
        self.attempts=[0,0,0]
        self.events=[]
        self.goals=None
        self.last=None

    def enqueue(self,plans):
        # Synchronize both arms. Each row of every five-step packet is executed.
        tracks=[[],[]]
        for arm,stages in enumerate(plans):
            start=self.last[arm]
            for name,n,end in stages:
                path=interpolate(start,end,n)
                tracks[arm].extend((name,path[j:j+5]) for j in range(0,n,5))
                start=end
        for i in range(max(map(len,tracks))):
            name,block=zip(*(t[i] if i<len(t) else ('idle',np.tile(self.last[a],(5,1))) for a,t in enumerate(tracks)))
            self.queue.append(('+'.join(name),np.hstack(block)))

    def plan(self):
        assignments=[[],[]]
        for c in sorted(self.remaining):
            if self.attempts[c]>=2: continue
            p,d=self.goals[c]
            arm=int(.65*p[1]+.35*d[1]<-.25918)
            assignments[arm].append(c)
        # Outside destinations first. Keep concurrent pick sites separated.
        todo=[next(iter(cs),None) for cs in assignments]
        if None not in todo and np.linalg.norm(self.goals[todo[0],0]-self.goals[todo[1],0])<.16:
            todo[1]=None
        plans=[[],[]]
        for arm,c in enumerate(todo):
            if c is None: continue
            p,d=self.goals[c]
            adjacent=any(np.linalg.norm(self.goals[k,0]-p)<.09 for k in set(range(3))-{c})
            plans[arm]=transfer(arm,c,p,d,adjacent,self.home[arm])
            self.active.append(c)
            self.attempts[c]+=1
            self.events.append(dict(color=COLORS[c],arm=arm,block=p.tolist(),paper=d.tolist(),across=adjacent))
        self.enqueue(plans)

    def refresh(self):
        """Only replan from a clear view after retreat. Never pursue a displaced block at its old site."""
        ready=True
        for c in sorted(self.remaining):
            raw=np.stack(self.history[-3:])[:,c,BLOCK]
            med=np.median(raw[:,:2],axis=0)
            if min(raw[:,2])<.45 or np.linalg.norm((raw[:,:2]-med)*[1280,720],axis=1).max()>9:
                ready=False
                continue
            point=backproject(med,-.22)
            delta=np.abs(point-self.goals[c,PAPER])
            if delta[0]<.07 and delta[1]<.11:
                self.completed.append(c)
                self.remaining.remove(c)
            elif .025<point[0]<.19 and -.57<point[1]<.07:
                self.goals[c,BLOCK]=point
            else:
                ready=False
        return ready

    def step(self,det,state):
        self.history.append(det)
        self.events=[]
        if self.last is None:
            self.last=state.astype(float).reshape(2,7)
            self.home=self.last.copy()
            self.home[:,6]=OPEN
            self.enqueue([[('settle',20,h)] for h in self.home])
        if not self.queue and self.goals is None:
            self.goals=locate(self.history)
        if not self.queue and self.goals is not None:
            if self.active and not self.refresh():
                return 'reobserve',np.tile(self.last.flatten(),(5,1))
            self.active=[]
            if self.remaining: self.plan()
        if not self.queue:
            return 'observe',np.tile(self.last.flatten(),(5,1))
        stage,actions=self.queue[0]
        measured=state.reshape(2,7)
        check=np.array([x in ('close','lift','release') for x in stage.split('+')])
        err=np.linalg.norm(measured[:,:3]-self.last[:,:3],axis=1)
        if np.any(check & (err>.006)) and getattr(self,'held',0)<2:
            self.held=getattr(self,'held',0)+1
            return 'tracking',np.tile(self.last.flatten(),(5,1))
        self.held=0
        self.queue.popleft()
        self.last=actions[-1].reshape(2,7).copy()
        return stage,actions

class VisualPolicy:
    mode="RGB geometry and measured arm feedback, absolute world poses"
    def __init__(self,out):
        self.out=out
        self.trace=[]
        self.frames=[]
        self.connections=0
    def reset(self):
        self.connections+=1
        self.sort=Sort()
    def step(self,images,state):
        idx=len(self.trace)
        det=detect(images[0])
        stage,sent=self.sort.step(det,state)
        row=dict(index=idx,observation=state.tolist(),sent=sent.tolist(),stage=stage,
                 detections=det.tolist(),plans=self.sort.events,
                 rgb_std=[float(im.std()) for im in images],shapes=[list(im.shape) for im in images])
        with (self.out/'feedback.jsonl').open('a') as f: print(json.dumps(row,allow_nan=False),file=f)
        self.trace.append(row)
        print('query',idx,stage,self.sort.events,'vis',np.round(det[:,:,2].ravel(),2),'ee',np.round(state[[0,1,2,6,7,8,9,13]],3),flush=True)
        cv2.imwrite(str(self.out/f'frame_{idx:03}_0.jpg'),images[0][:,:,::-1])
        panel=np.hstack([cv2.resize(images[0],(640,360)),np.vstack([cv2.resize(x,(240,180)) for x in images[1:]])])
        strip=np.full((42,880,3),[18,26,39],np.uint8)
        cv2.putText(strip,f'Isaac Sim   /   sort_blocks    |    RGB geometry    {idx*5/30:.2f} s    L+R: {stage}',
                    (14,28),0,.62,(222,244,249),1,cv2.LINE_AA)
        self.frames.append(np.vstack([strip,panel]).tobytes())
        return sent

if __name__=='__main__':
    from official04 import OUT,main
    main(VisualPolicy(OUT))
