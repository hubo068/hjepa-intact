"""Diagnostic single-apple script. Release point is a fixed calibrated basket waypoint."""
from scene57 import Script,pose
from moves43 import grab
from control44 import grasp_pose

class Controller(Script):
    kind='apple'
    def plan(self,i,coords):
        p=coords[0]
        if p is None:return [],dict(visible=False)
        a=int(p[1]<-.259)
        sl=slice(a*7,a*7+7)
        angle,yaw=90,0
        if self.j.get('transfer',False):
            pp,angle,yaw=grasp_pose(p,0,a)
            seq=grab(pp,angle,yaw)
            close,opening=1.90,4.5
        else:
            opening=self.j.get('open',5.35);close=self.j.get('close',3.45)
            seq=grab(p,angle,yaw,z=self.j.get('z',-.203),op=opening,close=close)
        h=self.h[i,sl].copy()
        # Approach a fixed point over the near half of the pink bin from each arm.
        d=[.233,-.297 if a else -.162]
        tip=seq[-1][2].copy();tip[2]+=.080
        seq.extend([('raise',20,tip),('carry',55,pose(d,-.073,close,57)),
            ('settle_over',10,pose(d,-.083,close,57)),('open',15,pose(d,-.083,5.5,57)),
            ('clear',20,pose(d,-.072,5.5,57)),('retreat',40,h),('wait',20,h)])
        return self.render(i,[(a,seq)]),dict(visible=True,pick=p.tolist(),goal=d,a=a)
