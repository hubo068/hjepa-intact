"""RGB only. Lab intrinsics from the registered H head camera."""
import cv2,numpy as np
from sort04 import backproject,interpolate
from moves43 import pose,path

def regions(image,kind):
    h,s,v=cv2.split(cv2.cvtColor(image,cv2.COLOR_RGB2HSV))
    H,W=h.shape
    x,y=np.meshgrid(np.arange(W),np.arange(H))
    if kind=='apple':
        masks=[((h<8)|(h>170))&(v>50)&(s>110)&(y>H*.396)&(y<H*.85)]
    else:
        roi=(s>34)&(v>55)&(y>H*.172)&(y<H*.85)&(x>W*.075)&(x<W*.925)
        masks=[(h>=lo)&(h<=hi)&roi for lo,hi in [(26,44),(141,178),(91,124)]]
    pts=[]
    for mask in masks:
        m=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,l,stat,center=cv2.connectedComponentsWithStats(m)
        point=None
        for k in (1+np.argsort(stat[1:,-1])[::-1]):
            a,b,w,h0,n=stat[k]
            if n<500 or not (.45<w/h0<2.5 and w<.165*W and h0<.25*H):continue
            if kind=='apple':
                uv=[a+w/2,b+h0/2]
                p=backproject(np.array(uv)/[W,H],-.204)+[.006,-.002]
            else:p=backproject(center[k]/[W,H],-.215)
            if -.09<p[0]<.34 and -.71<p[1]<.185:
                point=p;break
        pts.append(point)
    return pts

class Script:
    def __init__(self,d,j,home,dt,gpu):
        self.j=j;self.h=home;self.history=[[] for _ in home];self.paths=[None for _ in home]
    def act(self,q,readings,last):
        out=np.tile(last[:,None,:],(1,5,1));logs=[]
        for i,(state,ims,vs) in enumerate(readings):
            if q<=4:self.history[i].append(regions(ims[0],self.kind))
            if q==4:
                coords=[]
                for seq in zip(*self.history[i][-3:]):
                    pts=[x for x in seq if x is not None]
                    coords.append(np.median(pts,axis=0) if len(pts)>=2 else None)
                self.paths[i]=self.plan(i,coords)
            row=dict(stage='settle' if q<4 else 'wait')
            if self.paths[i]:
                u=(q-4)*5;path,info=self.paths[i]
                row.update(info)
                if u<len(path):
                    row.update(stage=path[u][0])
                    out[i]=np.stack([v for _,v in path[u:u+5]])
            logs.append(row)
        return out,logs
    def render(self,i,legs):
        curr=self.h[i].copy()
        seq=[]
        for a,steps in legs:
            sl=slice(a*7,a*7+7)
            for stage,v in path(curr[sl],steps):
                curr[sl]=v
                seq.append((stage,curr.copy()))
        return seq
