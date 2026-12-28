"""Designated red/green probes. Same phase clock. 'free' has no pose teacher."""
import numpy as np
from scipy.spatial.transform import Rotation
from sort04 import detect,interpolate,backproject
from moves43 import grab,path
from plan50 import choose_pose
from worker45 import tcp
from control44 import profile

SEQ=(('approach',40),('descend',15),('align',5),('close',10),('squeeze',5),('lift',20),('check',25))
CLOCK=[s for s,n in SEQ for _ in range(n//5)]
assert len(CLOCK)==24
def project(old,pred):
    """Symmetric reach, speed, table and separation limits on simulation commands."""
    old=old.reshape(2,7).copy()
    limited=[]
    effects=[]
    for target in pred.reshape(5,2,7):
        arm=old.copy()
        flags=[]
        for a in range(2):
            u,v=old[a],target[a]
            d=v[:3]-u[:3]
            dist=np.linalg.norm(d)
            if dist>.029:flags.append('xyz')
            arm[a,:3]=u[:3]+d*min(1,.029/max(dist,1e-9))
            base=Rotation.from_euler('xyz',u[3:6])
            shift=(Rotation.from_euler('xyz',v[3:6])*base.inv()).as_rotvec()
            angle=np.linalg.norm(shift)
            if angle>.23:flags.append('angle')
            if angle>.23:
                arm[a,3:6]=(Rotation.from_rotvec(shift*.23/angle)*base).as_euler('xyz')
            else:arm[a,3:6]=v[3:6]
            arm[a,6]=np.clip(v[6],max(0,u[6]-.96),min(5.717175,u[6]+.96))
            if abs(arm[a,6]-v[6])>1e-6:flags.append('jaw')
            p=tcp(arm[a])
            if np.any(p<[-.37,-.71,-.230]) or np.any(p>[.34,.19,.36]):
                flags.append('boundary')
                arm[a,:6]=u[:6]
        if np.linalg.norm(tcp(arm[0])-tcp(arm[1]))<.105:
            flags.append('separation')
            arm=old.copy()
        limited.append(arm.copy().ravel())
        effects.append(flags)
        old=arm
    return np.stack(limited),effects

class Pick:
    def __init__(self,j,i):
        self.mode=j['mode']
        self.color=j.get('color',0)
        self.arm=j.get('arm',1)
        self.attempt=1
        self.leg='specified'
        self.det=[]
        self.events=[]
        self.call=False
        self.last=None
        self.teacher=None
        self.valid=False

    def target_path(self):
        pts=[]
        for c in range(3):
            samples=[backproject(d[c,0,:2],-.22) for d in self.det[-3:] if d[c,0,2]>=.45]
            pts.append(np.median(samples,axis=0) if samples else None)
        a,c=self.arm,self.color
        p=pts[c]
        if p is None:
            self.events.append(dict(kind='missing'))
            return
        neighbors=[r for i,r in enumerate(pts) if i!=c and r is not None]
        pitch,yaw=choose_pose(p,a,c,neighbors,self.leg,'geometry',0,True)
        pick=p.copy()
        if pitch<80:pick[0]-=.003
        elif yaw==105:pick[1]+=.004
        elif abs(yaw)==90:pick[1]+=.0015*(1 if a else -1)
        g=profile(grab(pick,pitch,yaw),[n for _,n in SEQ])
        self.teacher=path(self.last[a],g)
        self.events.append(dict(kind='visual_plan',point=pick.tolist(),pitch=pitch,yaw=yaw))

    def step(self,ims,state):
        q=len(self.det)
        self.events=[]
        self.det.append(detect(ims[0]))
        if self.last is None:
            self.last=state.reshape(2,7).copy()
            home=self.last.copy()
            home[:,6]=4.5
            self.warm=np.hstack([interpolate(s,e,20) for s,e in zip(self.last,home)])
        if q<4:return 'settle', self.warm[5*q:5*q+5].copy()
        cmd=np.tile(self.last.reshape(1,14),(5,1))
        if self.mode=='screen':return 'screen',cmd
        if self.mode not in ('free','active','geometry','xyz','pose','jaw'):raise ValueError(self.mode)
        stage=CLOCK[q-4]
        if self.mode in ('geometry','xyz','pose','jaw'):
            if q==4:self.target_path()
            if self.teacher is not None:
                b=(q-4)*5
                track=self.teacher[b:b+5]
                assert track[0][0]==stage
                cmd[:,7*self.arm:7*self.arm+7]=np.stack([v for _,v in track])
        self.call=self.mode!='geometry'
        return stage,cmd

    def project(self,warped,cmd,row):
        if self.mode=='free':
            request=warped.copy()
        else:
            request=cmd.copy()
            k=7*self.arm
            sl={'active':slice(k,k+7),'xyz':slice(k,k+3),'pose':slice(k,k+6),'jaw':slice(k+6,k+7)}[self.mode]
            request[:,sl]=warped[:,sl]
        projected,why=project(self.last,request)
        row.update(safety=why,requested=request.tolist())
        return projected
