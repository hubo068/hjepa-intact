"""Finite horizon projection of frozen INTACT actions in the MuJoCo Cartesian frame."""
import os
import sys
from time import perf_counter
import cv2
import numpy as np
import osqp
from scipy import sparse

from audit import ROOT,save
from bridge04 import start
from physics04 import episode
from refine04 import DIMS,Refined
from serve04 import FIT,Live04
from table04 import to_state

# Only these eight components actuate this table. Rotation remains fixed.
XYZ=[0,1,2,4,5,6]
G=[3,7]
LO=to_state(np.array([[-.435,-.218,.0185]]*2),0.).astype(float)
HI=to_state(np.array([[.435,.213,.190]]*2),3.).astype(float)
LO,HI=np.minimum(LO,HI)[DIMS],np.maximum(LO,HI)[DIMS]
SCALE=np.array([.021,.021,.021,.96]*2)
SPAN=np.array([.070,.070,.070,3.]*2)
ACC=np.array([.017,.017,.017,.90]*2)
EDGE=np.array([.008,.008,.008,.4]*2)
D=np.kron(np.eye(5)-np.eye(5,k=-1),np.eye(8))
DD=D@D
A=sparse.csc_matrix(np.vstack((np.eye(40),D,DD)))
W_CURVE=3.
W_SPEED=.28
P=sparse.triu(sparse.csc_matrix(np.eye(40)+W_SPEED*D.T@D+W_CURVE*DD.T@DD),format="csc")


class Project:
    """State is the last TWO transmitted commands. Reset only at simulator reset."""
    def __init__(self,low=LO,high=HI,start=None):
        # Transmitted endpoints are float32. Round limits *inward* so the
        # previous boundary command remains feasible for the very next block.
        l,h=np.asarray(low,np.float32),np.asarray(high,np.float32)
        self.low=np.where(l.astype(float)<low,np.nextafter(l,np.float32(np.inf)),l).astype(float)
        self.high=np.where(h.astype(float)>high,np.nextafter(h,np.float32(-np.inf)),h).astype(float)
        self.prev=np.zeros(8) if start is None else np.array(start,float)
        if not ((self.low<=self.prev)&(self.prev<=self.high)).all():
            raise ValueError("initial command outside bounds")
        self.velocity=np.zeros(8)
        self.solver=None

    def __call__(self,block):
        begin=perf_counter()
        if block.shape!=(5,14) or not np.isfinite(block).all():
            raise ValueError("expected finite 5x14 actor sequence")
        actor=np.asarray(block[:,DIMS],float)
        p=self.prev
        target=np.clip(actor[-1],np.maximum(self.low,p-SPAN),np.minimum(self.high,p+SPAN))
        delta=(target-p)/SCALE
        # The reference defines a corridor only. The objective fits all actor
        # samples. Bound outlier influence by the travel on each axis, including
        # near-stationary axes which otherwise produce ill-conditioned active sets.
        chord=np.arange(1,6)[:,None]*delta/5
        cap=np.minimum(.55*np.abs(delta),2.)
        reference=chord+np.clip((actor-p)/SCALE-chord,-cap,cap)
        width=np.abs(delta)*.13
        lb=np.maximum(chord-width,(self.low-p)/SCALE)
        ub=np.minimum(chord+width,(self.high-p)/SCALE)
        lb[-1]=ub[-1]=delta
        # Monotonic in each coordinate: no lateral excursions on a vertical
        # grasp and no jaw reopening after closure. Limit both boundary speeds.
        vmax=np.ones((5,8))
        vmax[[0,-1]]=EDGE/SCALE
        vlow=-vmax*(delta<0)
        vhigh=vmax*(delta>0)
        offset=np.zeros_like(chord)
        offset[0]=self.velocity/SCALE
        low=np.vstack((lb,vlow,offset-ACC/SCALE)).ravel()
        high=np.vstack((ub,vhigh,offset+ACC/SCALE)).ravel()
        q=-reference.ravel()-W_CURVE*DD.T@offset.ravel()
        if (low>high).any() or not np.isfinite(q).all():
            raise ValueError("invalid QP update")
        if self.solver is None:
            self.solver=osqp.OSQP()
            self.solver.setup(P=P,q=q,A=A,l=low,u=high,verbose=False,
                eps_abs=5e-8,eps_rel=1e-8,max_iter=10000,polishing=False,rho_is_vec=False)
        else:
            self.solver.update(q=q,l=low,u=high)
        # A feasible witness even at a full sign reversal. No fallback path.
        tau=np.arange(1,6)[:,None]/5
        witness=(3-2*tau)*tau**2*delta
        self.solver.warm_start(x=witness.ravel(),y=np.zeros(120))
        sol=self.solver.solve(raise_error=True)
        if sol.info.status!="solved":
            raise RuntimeError(sol.info.status)
        sent=np.zeros((5,14),np.float32)
        sent[:,DIMS]=np.clip(p+sol.x.reshape(5,8)*SCALE,self.low,self.high)
        sent[-1,DIMS]=target
        cmd=sent[:,DIMS].astype(float)
        value=A@((cmd-p)/SCALE).ravel()
        if not np.isfinite(value).all() or np.any((value<low-1e-5)|(value>high+1e-5)):
            raise RuntimeError("projection violates command constraints")
        self.prev=cmd[-1].copy()
        self.velocity=cmd[-1]-cmd[-2]
        return sent,dict(iterations=int(sol.info.iter),solve_ms=(perf_counter()-begin)*1000,
                reach_clip_xyz_mm=float(np.max(np.abs(target-actor[-1])[XYZ])*1000),
                reach_clip_grip=float(np.max(np.abs(target-actor[-1])[G])),
                interior_xyz_mm=float(np.max(np.abs((cmd-p-chord*SCALE)[:-1,XYZ]))*1000))


class WholeBlock(Refined):
    def reset(self):
        super().reset()
        self.qp=Project()

    def step(self,images,state):
        raw=super().step(images,state)
        out,info=self.qp(raw)
        self.diag[-1].update(info)
        return out


def main():
    cv2.setNumThreads(1)
    folder=ROOT/"runs"/os.environ["RUN"]
    folder.mkdir(exist_ok=True)
    ckpt=ROOT/"runs/adapt04_20261226_220043/tracker.pt"
    live=Live04(FIT)
    seeds=list(range(500,510))
    modes=["qp5","endpoint","raw5"]
    protocol=dict(seeds=seeds,steps=160,actor=FIT.name,tracker=ckpt.parent.name,
            modes=modes,backend="MuJoCo Cartesian",transport="official_client",osqp=osqp.__version__,
            scale=SCALE.tolist(),acc=ACC.tolist(),edge=EDGE.tolist(),span=SPAN.tolist(),
            fixed_rotation=True,curve=W_CURVE,speed=W_SPEED)
    if not (folder/"protocol.json").exists():
        save(folder/"protocol.json",protocol)
    for kind in modes:
        if len(sys.argv)>1 and sys.argv[1]!=kind: continue
        cls=WholeBlock if kind=="qp5" else Refined
        policy=cls(live,ckpt,kind=="endpoint")
        with start(lambda:policy) as port:
            for seed in seeds:
                if len(sys.argv)>2 and int(sys.argv[2])!=seed: continue
                if (folder/f"{kind}_{seed}.json").exists():
                    raise FileExistsError("use a fresh run")
                r=episode(folder,seed,kind,policy,port,160,record=seed==seeds[0])
                assert r["blocks"]==len(policy.diag)
                if kind=="qp5":
                    assert not r["clipped_commands"]
                save(folder/f"{kind}_{seed}_actor.json",policy.diag)
                save(folder/f"{kind}_{seed}.json",r)
                print(kind,seed,r["stage"],r["n"],r["success"],r["reason"],r["clipped_commands"])


if __name__=="__main__":
    main()
