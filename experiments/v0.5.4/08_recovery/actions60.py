"""Identical single-target candidates in forked training and closed-loop evaluation."""
import numpy as np
from moves43 import path, place
from clearance58 import raise_mm
from timing58 import tcp
from sort04 import interpolate
from settle59 import variant
from retryplus59 import Retry, windows

NAMES=("continue","relift","regrab")
LABELS=("held","dip","empty","slip","unknown")


def side(c):
    return slice(0,7) if c==1 else slice(7,14)


def features(c,u,checks,state,goal):
    """32 causal values, no simulator labels, rewards, layout identifiers or commands."""
    assert 23<=u<=32 and len(checks)==u+1
    e=checks[-1]["evidence"]
    obs=[z["evidence"] for z in checks[16:]]
    def key(k):
        return np.asarray([v[k] for v in obs],float)
    jaw=key("jaw")
    z=key("height_mm")
    tip=tcp(state[side(c)])
    opposite=tcp(state[side(int(c!=1))])
    # Slice 7:14 for c=0,2. The opposite side for c=1 is the right arm.
    goal=np.asarray(goal)
    gap=e["gap_mm"] if e["gap_mm"] is not None else 150.
    row=[float(c==k) for k in range(3)]+[float(checks[-1]["label"]==k) for k in LABELS]
    row.extend([u, z[-1], jaw[-1], z[-1]-z[-2], z.max()-z[-1], jaw[-1]-jaw[-2],
        jaw.max()-jaw[-1], jaw[-1]-jaw.min(), e["front_score"],gap,e["nearest_mm"],
        e["offset_y_mm"],e["pad"],e["edge"],float(e["wrist_valid"]),
        key("pad").max(),key("edge").max(),key("pad")[-2],key("edge")[-2],
        np.linalg.norm(tip[:2]-goal[:2]),tip[0],tip[1],
        np.linalg.norm(tip-opposite),opposite[2]])
    assert len(row)==32 and np.isfinite(row).all()
    return [float(v) for v in row]


def carry(last,home,c,goal,u,relift):
    assert 23<=u<=32
    def place_from(start,seq):
        return np.stack([cmd for _,cmd in path(start,seq)])
    if not relift:
        # last is the recorded command just before the original carry started.
        seq=place(goal,close=last[6],carry=45,z=-.184)+[("retreat",40,home)]
        motion=place_from(last,seq)
        if c!=2:motion[-50:,2]+=raise_mm(np.arange(1,51))*.001
        return motion[(u-23)*5:]
    # Do not search for a different pixel. Reclose and lift along current XY.
    close=last.copy()
    close[6]=1.88
    up=close.copy()
    up[2]+=np.clip(-.133-tcp(close)[2],.012,.09)
    seq=[("close",5,close),("lift",15,up),("confirm",5,up)]
    seq+=place(goal,close=1.88,carry=30,z=-.184)+[("retreat",20,home)]
    motion=place_from(last,seq)
    if c!=2:motion[-30:,2]+=raise_mm(50*np.arange(1,31)/30)*.001
    assert len(motion)==120
    return motion


class Move60:
    def __init__(self,choice,c,q,last,home,goal,base,why):
        self.start=q
        self.c=c
        self.home=home
        self.u=u=q-4-28*c
        self.choice=choice
        self.retry=None
        if choice==2:
            cls=variant("parallel") if c==2 else Retry
            self.retry=cls(q,u,c,last,home,goal,why)
            self.cost=20+sum(windows(u))
        else:
            self.seq=carry(base if choice==0 else last,home,c,goal,u,choice==1).reshape(-1,5,7)
            self.cost=len(self.seq)*5
        assert self.cost<=min(180,((60 if c==0 else 118)-q)*5)

    def step(self,q,history,last):
        k=q-self.start
        if self.retry is not None:
            cmd,note=self.retry.act(q,history,last)
            if k>=4 and self.retry.target is None:self.cost=50
        else:
            cmd=self.seq[k] if k<len(self.seq) else np.tile(self.home,(5,1))
            note=None
        return cmd,note,dict(c=self.c,start=self.start,choice=self.choice,step=k,cost=self.cost)
