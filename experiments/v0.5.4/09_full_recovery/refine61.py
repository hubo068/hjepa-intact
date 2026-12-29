"""Diagnostic variants after the initial 12-site pilot. No position labels."""
import numpy as np
import cv2
from retry61 import Retry61,_sl,_radius,locate61
from moves43 import grab,path,pose
from retryplus59 import profile,windows,raise_mm
from scene_isaac04 import _hsv,_contours
from sort04 import interpolate
from timing58 import tcp


def shade(rgb,det,c):
    if c!=1 or det[c,0,2]>=.45:return det
    # In shadow the yellow sheet and cube may merge into one component.
    hsv=_hsv(rgb,1280)
    best=None
    for upper in (210,200,190,180,170,160,150,140,130):
        for edge in _contours(hsv,(18,35,65,255,44,upper)):
            x,y,w,h=cv2.boundingRect(edge)
            area=cv2.contourArea(edge)
            if not (42<=w<=95 and 42<=h<=91 and .65<w/h<1.56 and 1350<=area<=5400):continue
            score=area/(w*h)-.4*abs(w/h-1.06)-.2*abs(area-3150)/3150.
            if best is None or score>best[0]:best=(score,x+(w-1)/2,y+(h-1)/2)
    if best is None or best[0]<.24:return det
    det=det.copy()
    det[c,0]=[best[1]/1280,best[2]/720,min(.72,.35+.55*best[0])]
    return det


class Refine61(Retry61):
    def __init__(self,choice,c,q,last,home,goal,base,why,context):
        super().__init__(choice,c,q,last,home,goal,base,why,context)
        if choice!=3:
            # Change the source of occlusion by retreating to the outside.
            sl=_sl(self.original)
            end=home[sl].copy()
            end[0]-=.032
            end[1]+=.065 if self.original==0 else -.065
            end[2]+=.053
            self.view[1:]=np.vstack((interpolate(self.view[0,-1],end,11),np.tile(end,(4,1)))).reshape(3,5,7)

    def _plan(self,q,state,last,nominal):
        super()._plan(q,state,last,nominal)
        if self.target is None:return
        pickup,carry,back=windows(self.u)
        sl=_sl(self.arm)
        target=self.target
        xy=np.array(target["camera"][:2])
        pitch,yaw=target['pitch'],target['yaw']
        width=4.5
        z=-.216
        if self.choice>=4:
            # Narrow the open fingers between adjacent blocks. With a far
            # cross-table reach, orient the wrist towards the target.
            a=1 if self.arm else -1
            if _radius(xy,self.arm)>.60:
                pitch,yaw=(42.,a*43.) if self.choice==4 else (38.,a*52.)
            else:
                pitch,yaw=(74.,a*90.) if self.choice==4 else (84.,0.)
            width=3.10 if self.choice==4 else 3.28
            z=-.220
        point=xy.copy()
        point[0]-=.003 if pitch<80 else 0
        target.update(tip=point.tolist(),pitch=pitch,yaw=yaw,open=width)
        # Move the final hold from the lift to the return. The release now
        # begins early enough to give the object time to settle.
        approach={70:20,65:15,55:10}[pickup]
        squeeze=0 if pickup==55 else 5
        seq=profile(grab(point,pitch,yaw,z=z,op=width,close=1.88),
                    [approach,10,0,10,squeeze,15,0])
        lift=np.stack([p for _,p in path(last[sl],[s for s in seq if s[1]])])
        total=pickup+carry+back
        assert len(lift)==pickup-10
        angle,az=pitch,yaw
        if self.switched and _radius(self.goal,self.arm)>.56:
            angle=40.
            az=float(np.degrees(np.arctan2(self.goal[1]-(-.52518 if self.arm else .00682),
                                            self.goal[0]+.32165)))
        mid=pose(self.goal,-.167,1.88,angle,az)
        opening=mid.copy();opening[6]=4.5
        high=opening.copy();high[2]+=.080
        # A late alert has less than 110 commands after the view.
        n=total-len(lift)-carry
        release=np.vstack([interpolate(lift[-1],mid,carry),np.tile(mid,(3,1)),
                            interpolate(mid,opening,5),np.tile(opening,(3,1)),
                            interpolate(opening,high,7),interpolate(high,self.home[sl],n-18)])
        if self.c!=2:
            k=n-10
            release[-k:,2]+=.001*raise_mm(50*np.arange(1,k+1)/k)
        self.motion=np.vstack((lift,release)).reshape(-1,5,7)
        self.lengths=(pickup-10,carry,back+10)
        assert self.cost==20+len(self.motion)*5
