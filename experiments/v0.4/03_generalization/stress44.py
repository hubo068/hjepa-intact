"""External interventions on camera pixels or first grasp commands only."""
import numpy as np
from moves43 import grab,path

class Stress:
    def __init__(self,case):
        assert case in ('cover','miss','wrong','weak','weak30','blind_retry')
        self.case=case
        self.offset=0
        self.track=None
        self.log=[]

    def camera(self,images,q):
        self.log=[]
        if (self.case=='cover' and 1<=q<=7) or (self.case=='blind_retry' and 25<=q<=31):
            images=list(images)
            images[0]=np.zeros_like(images[0])
            self.log.append('mask')
        return images

    def act(self,ctrl,stage,ref,q):
        if ctrl.leg!='red' or ctrl.attempt!=1 or self.case=='cover':return ref
        if stage=='approach' and self.track is None:
            p=ctrl.goals[0,0].copy()
            yaw=105 if p[1]<-.42 else 90
            p[1]+=.004 if yaw==105 else .002
            if self.case=='wrong':
                p=ctrl.goals[2,0].copy()
                p[1]+=.0015
                yaw=90
            if self.case in ('miss','blind_retry'):p[0]-=.08
            jaw={'weak':2.32,'weak30':2.30}.get(self.case,1.9)
            steps=grab(p,90,yaw,close=jaw,approach=25)
            self.track=path(ctrl.home[1],[(s,t,x) for (s,_,x),t in zip(steps,[25,15,5,10,5,15,5])])
        if self.track is not None and self.offset<len(self.track) and stage!='observe':
            seq=self.track[self.offset:self.offset+5]
            assert stage==seq[0][0],(stage,seq[0][0])
            self.offset+=5
            ref=ref.copy()
            ref[:,7:]=np.stack([x for _,x in seq])
            self.log.append(self.case)
        return ref
