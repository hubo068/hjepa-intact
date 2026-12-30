"""Isolated expert collection only. No task scripts are used at model evaluation.

The first attempt and the recovery share one continuous physical trajectory.
No privileged data enter the teacher. Even if a challenge fails to dislodge
the object the teacher still performs the withdrawal and second dispatch.
Eligibility is decided later, from the recorded outcome, by collect73.
"""
from pathlib import Path
import numpy as np

START, RELEASE, CLEAR, RETRY, END = 4, 24, 30, 40, 94
CASES = ("high", "open", "weak", "open", "weak", "high", "weak", "open", "weak", "none")


def conditions(index):
    # Stratify within each ten-slot batch. Offset colours across root groups.
    if index not in range(8):
        raise ValueError("training and development only")
    return [[(i+index)%3, CASES[i]] for i in range(10)]


def instruction(q, c, active):
    ids=np.zeros(2, np.int64)
    skills=np.zeros(2, np.int64)
    if active and START<=q<END:
        u=q-START if q<CLEAR else 39+q-CLEAR if q<RETRY else q-RETRY
        a=int(c!=1)
        ids[a]=1+c*54+u
        skills[a]=1+int(u>=23)+int(u>=32)+int(u>=39)
    return ids,skills


def distort(packet, q, case):
    """Only change absolute control commands. No object edit or pose teleport."""
    if case=="high" and START+7<=q<START+18:
        # Suppress descent at the original XY during close, lift to normal height.
        from timing58 import tcp
        packet[:,2]+=np.maximum(-.158-tcp(packet)[:,2],0.)
        return True
    if RELEASE<=q<CLEAR and case in ("open","weak"):
        packet[:,6]=4.5 if case=="open" else 3.06
        return True
    return False


def lift_clear(last,home):
    from timing58 import tcp
    from sort04 import interpolate
    top=last.copy()
    top[2]+=np.clip(-.09-tcp(last)[2],0.,.09)
    top[6]=4.5
    return np.vstack([interpolate(last,top,10),interpolate(top,home,30),
                      np.tile(home,(10,1))]).reshape(10,5,7)


def program(last, home, c, pick, paper, others):
    from control44 import target, profile
    from plan50 import choose_pose
    from moves43 import grab,place,path
    a=int(c!=1)
    h=pick.copy()
    pitch,yaw=choose_pose(h,a,c,others,"specified","geometry",0,True)
    if pitch<80:
        h[0]-=.003
    elif yaw==105:
        h[1]+=.004
    elif abs(yaw)==90:
        h[1]+=.0015*(1 if a else -1)
    goals=np.zeros((3,2,2))
    goals[c,1]=paper
    dst=target(goals,c,a)
    chain=profile(grab(h,pitch,yaw),[35,15,5,10,5,20,25])
    chain+=place(dst,carry=45,z=-.184)
    above=chain[-1][2].copy()
    above[2]+=.060
    chain+=[("rise",15,above),("withdraw",40,home),("stay",10,home)]
    motion=np.stack([entry for _,entry in path(last,chain)]).reshape(-1,5,7)
    assert len(motion)==54
    return motion


class Collector:
    def __init__(self,folder,job,home,dt,gpu):
        self.home=home
        self.job=job
        self.mem=[[] for _ in home]
        self.goal=[None for _ in home]
        self.motion=[None for _ in home]
        self.pick=[None for _ in home]

    def act(self,q,frames,last):
        from sort04 import detect,backproject
        from retry61 import locate61
        rows=[]
        commands=np.repeat(self.home[:,None,:],5,axis=1).astype(float)
        for i,(_,images,_) in enumerate(frames):
            c,case=self.job["challenge"][i]
            arm=int(c!=1)
            sl=slice(7*arm,7*arm+7)
            current=last[i,sl]
            home=self.home[i,sl]
            if q<=START or RETRY-3<=q<=RETRY:
                self.mem[i].append(detect(images[0]))
            if q in (START,RETRY):
                # Second dispatch uses only four new post-withdrawal frames.
                hist=self.mem[i][-4:]
                if q==START:
                    pts=[backproject(d[c,1,:2],-.233) for d in hist[-3:] if d[c,1,2]>=.65]
                    if len(pts)>=2:
                        self.goal[i]=np.median(pts,axis=0)
                found=locate61(hist,c)
                self.pick[i]=None
                self.motion[i]=None
                if found is not None and self.goal[i] is not None:
                    self.pick[i]=found[0]
                    others=[p[0] for k in range(3) if k!=c and (p:=locate61(hist,k)) is not None]
                    self.motion[i]=program(current,home,c,self.pick[i],self.goal[i],others)
            active=self.pick[i] is not None
            ids,skills=instruction(q,c,active)
            goals=np.zeros((2,4))
            injected=False
            if ids[arm]:
                goals[arm]=np.r_[self.pick[i],self.goal[i]]
                if q<CLEAR:
                    commands[i,:,sl]=self.motion[i][min(q-START,22)]
                    injected=distort(commands[i,:,sl],q,case)
                elif q<RETRY:
                    if q==CLEAR:
                        self.motion[i]=lift_clear(current,home)
                    commands[i,:,sl]=self.motion[i][q-CLEAR]
                else:
                    commands[i,:,sl]=self.motion[i][q-RETRY]
            rows.append(dict(c=c,case=case,injected=injected,ids=ids.tolist(),
                             skills=skills.tolist(),goals=goals.tolist()))
        return commands,rows

    def close(self):
        pass


def execute(env,policy,d,job,task,dino):
    from unittest.mock import patch
    from zipfile import ZipFile, ZIP_STORED
    import torch
    import bench58,controller58
    from baseline62 import StepTap,PolicyTap
    from sensor65 import small, visual
    sim,tap=StepTap(env),PolicyTap(policy)
    original=bench58.sense
    counts=[5]*10
    views=[]
    device=env.unwrapped.device
    with ZipFile(d/"views65.zip","x",compression=ZIP_STORED,allowZip64=True) as archive:
        def sense(obs,policy,i):
            row=original(obs,policy,i)
            for k,buf in enumerate(row[-1]):
                archive.writestr(f"{i}_{counts[i]:03}_{k}.jpg",buf)
            counts[i]+=1
            return row

        class Recorder(Collector):
            def act(self,q,frames,last):
                if q>=START:
                    views.append(visual(dino,[small(im) for x in frames for im in x[1]],device))
                return super().act(q,frames,last)

        with patch.object(bench58,"sense",sense),patch.object(controller58,"Controller",Recorder):
            bench58.run(sim,tap,d,job,task)
    assert counts==[119]*10 and len(views)==114
    sent=np.stack(tap.sent).reshape(114,10,5,14).transpose(1,0,2,3)
    native=torch.stack(sim.native).cpu().numpy()
    with (d/"actual73.npz").open("xb") as f:
        np.savez_compressed(f,views=np.stack(views,axis=1),sent=sent,native=native)
