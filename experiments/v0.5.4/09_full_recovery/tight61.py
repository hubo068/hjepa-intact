"""Local third pilot. Action IDs 3, 4, 5 index three same-arm grasps.

pilot61 supplies the front detections after refine61.shade. Only the
observed block positions and the known arm determine the grasp family.
"""
import numpy as np

from retry61 import Retry61, _sl, _radius, locate61
from retryplus59 import profile, windows, raise_mm
from moves43 import grab, path, pose
from sort04 import interpolate
from timing58 import tcp


def angles(p, a, c, index):
    sign = 1 if a else -1
    radius = _radius(p,a)
    if radius > .60:
        pitch,yaw = ((45.,40.),(41.,49.),(36.,42.))[index]
        return "reach", pitch, sign*yaw
    if c == 1:
        pitch,yaw = ((88.,0.),(80.,45.),(85.,90.))[index]
        return "turn", pitch, sign*yaw
    pitch = 90. if radius < .54 else 66.
    return "diagonal", pitch, sign*(35.,43.,50.)[index]


def offset(frames, p, c, pitch):
    # A small motion away from the aggregate of nearby visual candidates.
    # In a symmetric gap, opposing contributions cancel.
    push = np.zeros(2)
    count = 0
    for other in range(3):
        if other == c:
            continue
        v = locate61(frames,other)
        if v is None:
            continue
        d = p-v[0]
        norm = np.linalg.norm(d)
        if .025 < norm < .085:
            push += d/norm * np.clip((.085-norm)/.025,0.,1.)
            count += 1
    delta = .003*push/max(1.,float(np.linalg.norm(push)))
    if pitch < 65.:
        delta[0] -= .003
    return delta,count


def transfer(start, finish, n):
    # Interpolate orientation with the standard trajectory builder. Correct
    # the changing tool offset so pitching the wrist cannot dip the TCP
    # through the table. Descend only near the destination.
    seq = interpolate(start,finish,n)
    t = np.arange(1,n+1,dtype=float)/n
    w = t*t*(3.-2.*t)
    a,b = tcp(start),tcp(finish)
    tip = a+w[:,None]*(b-a)
    lower = np.clip((t-.55)/.45,0.,1.)
    tip[:,2] = a[2]+lower*lower*(3.-2.*lower)*(b[2]-a[2])
    seq[:,:3] += tip-tcp(seq)
    return seq


class Tight61(Retry61):
    """Inherits _clear_view, clock, missing-target policy and packet logs."""

    def _select(self,q,point,state,nominal):
        return "tight_original"

    def _plan(self,q,state,last,nominal):
        found = locate61(self.frames,self.c,self.prior)
        if found is None:
            return super()._plan(q,state,last,nominal)
        p,source,views = found
        self.reason = "tight_original"
        a, idx = self.original, self.choice-3
        sl = _sl(a)
        kind,pitch,yaw = angles(p,a,self.c,idx)
        delta,neighbors = offset(self.frames,p,self.c,pitch)
        point = p+delta
        opening, closed = 4.30, 1.88
        pick0,carry0,back0 = windows(self.u)
        total = pick0+carry0+back0
        approach = {70:20,65:15,55:10}[pick0]
        # For short reconnections, give the released object five extra
        # settling controls. Preserve approach time for distant pickups.
        if approach == 20 and np.linalg.norm(tcp(last[sl])[:2]-point) < .225:
            approach = 15
        steps = profile(grab(point,pitch,yaw,z=-.217,op=opening,close=closed),
                        [approach,10,0,10,0,10,10])
        lift = np.stack([x for _,x in path(last[sl],[s for s in steps if s[1]])])
        pickup = len(lift)
        carry = 20
        back = total-pickup-carry
        drop_pitch,drop_yaw,z = pitch,yaw,-.184
        if self.c == 1:
            # Turn a near-vertical pickup into an oblique release. Each
            # arm pose is selected without observing the block quaternion.
            drop_pitch,drop_yaw = ((40.,-5.),(32.,-22.),(45.,-53.))[idx]
            z = -.168
        mid = pose(self.goal,z,closed,drop_pitch,drop_yaw)
        opened = mid.copy()
        opened[6] = 4.5
        up = opened.copy()
        up[2] += .075
        # Start opening immediately at the end of transfer. The shortest
        # schedule leaves 25 controls from the end of opening to deadline.
        retreat = np.vstack((interpolate(mid,opened,5),np.tile(opened,(3,1)),
                             interpolate(opened,up,7),interpolate(up,self.home[sl],back-15)))
        if self.c != 2:
            n = back-8
            retreat[-n:,2] += .001*raise_mm(50*np.arange(1,n+1)/n)
        seq = np.vstack((lift,transfer(lift[-1],mid,carry),retreat))
        if (back < 30 or len(seq)+20 != self.cost or
                not np.isfinite(seq).all() or self.switched or self.arm != self.original):
            raise RuntimeError("invalid tight-grasp motion")
        self.motion = seq.reshape(-1,5,7)
        self.lengths = (pickup,carry,back)
        self.target = dict(camera=[*p.tolist(),-.220],tip=point.tolist(),pitch=pitch,yaw=yaw,
                           arm=a,source=source,views=views,adjust_mm=(delta*1000.).tolist(),
                           open=opening,neighbors=neighbors,family=kind,index=idx,
                           drop_pitch=drop_pitch,drop_yaw=drop_yaw,drop_z=z,
                           open_end=20+pickup+carry+5,after_open=back-5)
