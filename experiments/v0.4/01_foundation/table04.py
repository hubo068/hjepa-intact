"""Independent bimanual MuJoCo tabletop for sort_blocks development.
Three slides plus two fingers per arm. No articulated IK or Isaac Sim claims.
All object motion is produced by contacts and gravity. Ground truth only for scoring.
"""
import numpy as np
import mujoco as mj
from scene04 import detect, COLORS

HOME=np.array([[-.397,-.164,.112],[.397,-.164,.112]])
OPEN=.041
MIN=.014
GAIN=.009
SCALE=np.array([.96,-.54])
CAMERA_Z=1.60


def cfg(seed):
    rng=np.random.default_rng(seed)
    xs=np.array([-.225,0.,.225])
    plates=np.stack([rng.permutation(xs)+rng.uniform(-.010,.010,3),
                     rng.uniform(.088,.121,3)],1)
    half=rng.permutation([.014,.016,.017])
    blocks=np.stack([rng.permutation(xs)+rng.uniform(-.055,.055,3),
                     rng.uniform(-.175,-.054,3),half+.001],1)
    return plates,blocks,half,rng.uniform(-.18,.18,3)


def xml(seed):
    plates,blocks,half,yaws=cfg(seed)
    body=[]
    actuators=[]
    for i,(x,y,z) in enumerate(HOME):
        body.append(f'<body name="hand{i}" pos="{x} {y} {z}" gravcomp="1">')
        for j,axis in enumerate(("1 0 0","0 1 0","0 0 1")):
            body.append(f'<joint name="h{i}{j}" type="slide" axis="{axis}"/>')
            actuators.append(f'<position joint="h{i}{j}" kp="2400" kv="48"/>')
        body.append(f'<camera name="wrist{i}" pos="0 0 .155" fovy="66"/>')
        body.append('<geom type="box" pos="0 -.031 .048" size=".056 .006 .009" mass=".21" rgba=".13 .16 .20 1" contype="0" conaffinity="0"/>')
        for j,sign in enumerate((-1,1)):
            body.append(f'<body name="finger{i}{j}" gravcomp="1" pos="{sign*OPEN} 0 0"><joint name="f{i}{j}" type="slide" axis="{sign} 0 0" range="-.027 .001" limited="true"/>'
                        f'<geom name="pad{i}{j}" size=".004 .015 .014" mass=".026" rgba=".09 .13 .16 1" friction="2.5 .01 .001" condim="4"/></body>')
            actuators.append(f'<position joint="f{i}{j}" kp="680" kv="7"/>')
        body.append('</body>')
    for i,((px,py),(x,y,z),h,yaw) in enumerate(zip(plates,blocks,half,yaws)):
        paper=(".69 .28 .33",".86 .74 .22",".24 .52 .36")[i]
        block=(".63 .065 .052",".85 .66 .026",".42 .56 .12")[i]
        body.append(f'<geom name="paper{i}" type="box" pos="{px} {py} .0001" size=".084 .043 .0001" rgba="{paper} 1" contype="0" conaffinity="0"/>')
        body.append(f'<body name="cube{i}" pos="{x} {y} {z}" euler="0 0 {yaw}"><freejoint/>'
                    f'<geom name="block{i}" size="{h} {h} {h}" mass=".027" friction="1.5 .006 .001" condim="4" rgba="{block} 1"/></body>')
    fovy=np.degrees(2*np.arctan(.27/CAMERA_Z))
    return f"""<mujoco model="sort_blocks_cartesian">
      <compiler angle="radian"/>
      <option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="10" iterations="50"/>
      <default><geom type="box" solref=".004 1" solimp=".95 .99 .001" friction="1 .005 .0001"/></default>
      <visual><global offwidth="512" offheight="288"/><quality shadowsize="1024"/><headlight ambient=".58 .58 .58" diffuse=".31 .31 .31" specular="0 0 0"/></visual>
      <worldbody>
        <light pos=".1 -.25 1.5" dir="-.1 .2 -1" diffuse=".18 .18 .18" specular="0 0 0" castshadow="true"/>
        <camera name="front" pos="0 0 {CAMERA_Z}" fovy="{fovy}"/>
        <geom name="table" type="box" pos="0 0 -.02" size=".55 .33 .02" rgba=".84 .84 .81 1"/>
        {''.join(body)}
      </worldbody><actuator>{''.join(actuators)}</actuator>
    </mujoco>"""


def to_state(xyz,g):
    delta=xyz-HOME
    out=np.zeros((2,7))
    out[:,0]=delta[:,1]
    out[:,1]=-delta[:,0]
    out[:,2]=delta[:,2]
    out[:,6]=g
    return out.flatten().astype(np.float32)


def pose(s):
    q=s.reshape(2,7)
    return HOME+q[:,[1,0,2]]*[-1,1,1],q[:,6].copy()


class Table:
    def __init__(self,seed):
        self.plates,_,self.half,_=cfg(seed)
        self.m=mj.MjModel.from_xml_string(xml(seed))
        self.d=mj.MjData(self.m)
        self.render=mj.Renderer(self.m,height=288,width=512)
        self.command=HOME.copy()
        self.grip=np.zeros(2)
        self.max_height=np.zeros(3)
        self.initial=None
        self.clips=0
        self.contacts=np.zeros(3,dtype=int)
        mj.mj_step(self.m,self.d,nstep=100)
        self.initial=self.centers()
        self.cubes={self.m.geom(f"block{i}").id:i for i in range(3)}
        self.pads={self.m.geom(f"pad{i}{j}").id for i in range(2) for j in range(2)}

    def centers(self):
        return np.stack([self.d.body(f"cube{i}").xpos for i in range(3)])

    def state(self):
        a=self.d.qpos[:10].reshape(2,5)
        return to_state(HOME+a[:,:3],-a[:,3:].mean(1)/GAIN)

    def rgb(self,cam):
        self.render.update_scene(self.d,camera=cam)
        return self.render.render().copy()

    def execute(self,block):
        if block.shape!=(5,14) or not np.isfinite(block).all():
            raise ValueError("bad action")
        for row in block:
            xyz,grip=pose(row)
            tgt=np.clip(xyz,[-.435,-.218,.0185],[.435,.213,.190])
            delta=np.clip(tgt-self.command,-.022,.022)
            if (abs(delta-(xyz-self.command))>1e-5).any() or (grip>3.001).any() or (grip<-.001).any():
                self.clips+=1
            self.command+=delta
            self.grip=np.clip(grip,0.,3.)
            a=self.d.ctrl.reshape(2,5)
            a[:,:3]=self.command-HOME
            a[:,3:]=-GAIN*self.grip[:,None]
            mj.mj_step(self.m,self.d,nstep=25)
            self.max_height=np.maximum(self.max_height,self.centers()[:,2])
            for c in self.d.contact:
                i,j=int(c.geom1),int(c.geom2)
                if i in self.pads and j in self.cubes: self.contacts[self.cubes[j]]+=1
                if j in self.pads and i in self.cubes: self.contacts[self.cubes[i]]+=1
            if not np.isfinite(self.d.qpos).all() or any(w.number for w in self.d.warning):
                raise ValueError("Physics instability")

    def metrics(self):
        xyz,g=pose(self.state())
        p=self.centers()
        speed=np.linalg.norm(self.d.qvel[10:].reshape(3,6)[:,:3],axis=1)
        # Exact projected OBB extents along each horizontal axis.
        extent=np.stack([np.abs(self.d.body(f"cube{i}").xmat.reshape(3,3)[:2]).sum(1)*self.half[i] for i in range(3)])
        inside=(np.abs(p[:,:2]-self.plates)+extent<=[.084,.043]).all(1)
        ok=inside & (np.abs(p[:,2]-self.half)<.003) & (speed<.01)
        home=bool((np.linalg.norm(xyz-HOME,axis=1)<.015).all() and (np.abs(g)<.12).all())
        return dict(placed=ok.tolist(),n=int(ok.sum()),home=home,pass_frame=bool(ok.all() and home),
                  peaks_m=self.max_height.tolist(),contact_samples=self.contacts.tolist(),
                  center=p.tolist(),speed=speed.tolist(),moved_m=np.linalg.norm(p-self.initial,axis=1).tolist(),
                  clipped_commands=self.clips)

    def close(self):
        self.render.close()


def unproject(xy,height):
    # The calibrated pinhole looks straight down. No access to body coordinates.
    return (xy-.5)*SCALE*(1-height/CAMERA_Z)


class VisualServo:
    """A sequential visual control baseline, distinct from the neural policy."""
    def local_move(self,stage,delta):
        limit=.036 if stage in ("lower","descend","lift") else .069
        grip=3. if stage in ("close","lift","carry","descend") else 0.
        return delta*min(1.,limit/max(np.linalg.norm(delta),1e-5)),grip

    def reset(self):
        self.stage="scan"
        self.count=0
        self.index=0
        self.attempts=[0]*3
        self.transitions=[]
        self.confirm=0
        self.stable=None
        self.fail=None

    def step(self,images,state):
        xyz,g=pose(state)
        targets=xyz.copy()
        gt=g.copy()
        d=detect(images[0])
        stage=self.stage
        def change(k):
            self.transitions.append([self.index,stage,k])
            self.stage=k
            self.count=0
        self.count+=1
        if stage=="scan":
            candidates=[k for k in range(3) if min(d[k,:,2])>=.45]
            if len(candidates)==3:
                self.index=i=0
                self.paper=np.array([unproject(p,.0002) for p in d[:,1,:2]])
                self.pick=np.array([unproject(p,.031) for p in d[:,0,:2]])
                self.arm=int(self.pick[i,0]>0)
                change("approach")
            elif self.count>=6:
                self.fail="missing detection"
                change("stop")
        elif stage not in ("done","stop"):
            i=self.index
            arm=self.arm
            if stage=="approach" and d[i,0,2]>.52:
                self.pick[i]=unproject(d[i,0,:2],.031)
            if d[i,1,2]>.6 and stage in ("approach","close"):
                new=unproject(d[i,1,:2],.0002)
                if np.linalg.norm(new-self.paper[i])<.02: self.paper[i]=new
            pick=self.pick[i]
            zone=self.paper[i]
            plan=[("approach",pick,.112),("lower",pick,.019),("close",pick,.019),
                  ("lift",pick,.107),("carry",zone,.107),("descend",zone,.024),
                  ("open",zone,.024),("retract",zone,.112),("home",HOME[arm,:2],.112)]
            if stage=="verify":
                if d[i,0,2]>.40:
                    pos=unproject(d[i,0,:2],.031)
                    good=(abs(pos-zone)<[.057,.023]).all()
                    stable=self.stable is not None and np.linalg.norm(pos-self.stable)<.007
                    self.confirm=self.confirm+1 if good and stable and g[arm]<.15 else 0
                    self.stable=pos
                else:
                    self.confirm=0
                    self.stable=None
                if self.confirm>=3:
                    self.confirm=0
                    self.stable=None
                    if i==2: change("done")
                    else:
                        self.index+=1
                        self.arm=int(self.pick[i+1,0]>0)
                        change("approach")
                elif self.count>=7:
                    if self.attempts[i]<1 and d[i,0,2]>.50 and not good:
                        self.attempts[i]+=1
                        self.pick[i]=pos
                        self.arm=int(pos[0]>0)
                        change("approach")
                    else:
                        self.fail="placement uncertain"
                        change("stop")
            else:
                j=next(k for k,o in enumerate(plan) if o[0]==stage)
                _,xy,z=plan[j]
                delta=np.r_[xy,z]-xyz[arm]
                move,gr=self.local_move(stage,delta)
                targets[arm]+=move
                gt[arm]=gr
                reached=np.linalg.norm(delta)<.004
                if stage=="close": reached=g[arm]>1.2 and self.count>=2
                if stage=="open": reached=g[arm]<.15 and self.count>=2
                if reached: change(plan[j+1][0] if j+1<len(plan) else "verify")
                elif self.count>18:
                    self.fail=stage+" timeout"
                    change("stop")
        out=to_state(targets,gt)
        return np.linspace(state,out,6,dtype=np.float32)[1:]
