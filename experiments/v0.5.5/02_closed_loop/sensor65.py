"""Causal visual skill interface for online and recorded observations.

All transforms are per arm. The low level receives the current instruction
and elapsed packets since its dispatch. No future command, scene truth, force,
expert closure time or observed task outcome is available at the input.
"""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from sort04 import detect, backproject
from calibrate65 import closure, jaw_value

START = (4,32,60)
SPAN = 54
BINS = 1+3*SPAN
TASKS = ("wait","pick","carry","place","withdraw")
SCALE = np.array([.15,.26,.16,1.,1.,1.,1.])
DELTA = np.array([.03,.03,.03,.3,.3,.3,.5])


def tcp(state):
    """World XYZ at fingertip center, rotation vector, increasing closure."""
    x = np.asarray(state)
    a = x.reshape(-1,7)
    rot = Rotation.from_euler("xyz",a[:,3:6])
    xyz = a[:,:3] + rot.apply([.154,0.,0.])
    return np.column_stack([xyz,rot.as_rotvec(),closure(a[:,6])]).reshape(x.shape)


def wrist(encoded):
    x = np.asarray(encoded)
    a = x.reshape(-1,7)
    rot = Rotation.from_rotvec(a[:,3:6])
    xyz = a[:,:3] - rot.apply([.154,0.,0.])
    return np.column_stack([xyz,rot.as_euler("xyz"),jaw_value(a[:,6])]).reshape(x.shape)


def small(rgb):
    h,w = rgb.shape[:2]
    nw,nh = round(224*w/max(h,w)),round(224*h/max(h,w))
    v = np.full((224,224,3),114,np.uint8)
    j,i = (224-nh)//2,(224-nw)//2
    v[j:j+nh,i:i+nw] = cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_LINEAR)
    return v


def visual(dino, rgb, device):
    import torch
    x = torch.as_tensor(np.stack(rgb),device=device).permute(0,3,1,2).float()/255.
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        return dino(x).half().cpu().numpy().reshape(-1,3,384)


def signal(q):
    # Common high level. No separate grasp, open or squeeze signal.
    ids,skills = np.zeros(2,int),np.zeros(2,int)
    for c,t in enumerate(START):
        u,a = q-t,int(c!=1)
        if 0 <= u < SPAN:
            assert ids[a]==0
            ids[a] = 1+c*SPAN+u
            skills[a] = 1 if u<23 else 2 if u<32 else 3 if u<39 else 4
    return ids,skills


class Vision:
    def __init__(self):
        self.history = []
        self.papers = [None]*3
        self.pick = [None]*3
        self.targets = [False]*3

    def step(self,q,front):
        assert len(self.history)==q
        needed = any(t-3<=q<=t for t in START)
        self.history.append(detect(front) if needed else None)
        if q==4:
            for c in range(3):
                p = [backproject(r[c,1,:2],-.233) for r in self.history[-3:] if r[c,1,2]>=.65]
                if len(p)>=2:
                    self.papers[c]=np.median(p,axis=0)
        if q in START:
            c = START.index(q)
            centers=[backproject(r[c,0,:2],-.220) for r in self.history[-3:] if r[c,0,2]>=.45]
            if not centers:
                r=self.history[-4]
                if r[c,0,2]>=.45:
                    centers=[backproject(r[c,0,:2],-.220)]
            if centers and self.papers[c] is not None:
                p = np.median(centers,axis=0)[:2]
                if .005<p[0]<.18 and -.61<p[1]<.08:
                    self.pick[c]=p
                    self.targets[c]=True
        ids,skills=signal(q)
        goal=np.zeros((2,4),float)
        for a,token in enumerate(ids):
            if not token:
                continue
            c=(token-1)//SPAN
            if self.targets[c]:
                goal[a]=np.r_[self.pick[c],self.papers[c][:2]]
            else:
                ids[a]=skills[a]=0
        return ids,skills,goal


def measurements(measured,previous):
    """Five measured post-step wrist samples and corresponding actual requests."""
    assert measured.shape == previous.shape and measured.shape[-2:]==(5,14)
    a,b=tcp(measured),tcp(previous)
    scale,delta=np.tile(SCALE,2),np.tile(DELTA,2)
    x=np.concatenate([a/scale,(a-b)/delta],-1)
    return x.astype(np.float32),(b/scale).astype(np.float32)
