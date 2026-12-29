"""Causal active-view retries for sort_blocks. Poses are in metres and radians.

The caller owns the final dual-arm projector. Only observable detections
and measured/issued arm states enter this controller. No simulator labels.
"""
import numpy as np

from moves43 import grab, place, path
from retryplus59 import choose_pose, profile, windows, raise_mm
from settle59 import trajectory
from sort04 import backproject, interpolate
from timing58 import tcp


def _sl(a):
    return slice(7*a, 7*a+7)


def _body(v):
    x = np.asarray(v, dtype=float)
    if x.shape != (14,) or not np.isfinite(x).all():
        raise ValueError("expected 14 finite arm readings")
    return x


def _point(frame, c):
    if frame is None:
        return None
    v = np.asarray(frame, dtype=float)[c, 0]
    if not (np.isfinite(v).all() and .31 <= v[2] <= 1.
            and 0 < v[0] < 1 and 0 < v[1] < 1):
        return None
    p = backproject(v[:2], -.220)
    if -.060 < p[0] < .300 and -.65 < p[1] < .125:
        return p, float(v[2])
    return None


def locate61(frames, c, prior=()):
    """Prefer a recent consensus among the four post-alert images.

    With a single good new view require two consistent earlier views too.
    A cached pick point alone can never authorize another descent.
    """
    fresh = [_point(f, c) for f in frames[-4:]]
    candidates = [(k, *p) for k, p in enumerate(fresh) if p is not None]
    if not candidates or candidates[-1][0] < len(fresh)-2:
        return None
    clusters = []
    for t, p, score in candidates:
        peers = [(k,v,s) for k,v,s in candidates if np.linalg.norm(v-p) <= .014]
        if len(peers) < 2 or peers[-1][0] < len(fresh)-2:
            continue
        if len(peers) == 2 and max(s for _,_,s in peers) < .40:
            continue
        xy = np.median([v for _,v,_ in peers], axis=0)
        if np.linalg.norm(xy-candidates[-1][1]) > .022 and candidates[-1][2] >= .55:
            continue
        clusters.append((len(peers), peers[-1][0], sum(s for _,_,s in peers), xy))
    if clusters:
        n, _, _, xy = max(clusters, key=lambda a:a[:3])
        return xy, "fresh", n
    if len(candidates) == 1 and candidates[0][2] >= .60:
        xy = candidates[0][1]
        earlier = [_point(f,c) for f in prior[-3:]]
        support = [v for v in earlier if v is not None and v[1] >= .45
                   and np.linalg.norm(v[0]-xy) <= .010]
        if len(support) >= 2:
            return xy, "fresh_confirmed_by_history", 1
    return None


def _clear_view(last, home, a):
    # Retract laterally toward the body's own side, away from the central
    # camera ray. Last five steps hold the raised pose for a settled view.
    p = tcp(last)
    high = last.copy()
    high[2] += np.clip(-.065-p[2], 0., .115)
    high[6] = 4.5
    side = high.copy()
    side[0] -= min(.155, max(0., p[0]+.14))
    sign = 1. if a == 0 else -1.
    lateral = sign*np.clip(.45*abs(tcp(home)[1]-p[1])+.065, .065, .135)
    side[1] += np.clip(p[1]+lateral, -.657, .142)-p[1]
    return np.vstack((interpolate(last,high,5), interpolate(high,side,10),
                      np.tile(side,(5,1)))).reshape(4,5,7)


def _radius(p, a):
    return float(np.hypot(p[0]+.32165, p[1]-(-.52518 if a else .00682)))


def _aim(p, a, c, others, context, adapt):
    # Keep geometry identical to RetryPlus59 for the view-only control.
    pitch, yaw = choose_pose(p,a,c,others,"specified","geometry",0,True)
    previous = context.get("pick")
    adjust = np.zeros(2)
    if adapt:
        sign = 1 if a else -1
        radius = _radius(p,a)
        old = context.get("yaw")
        old_yaw = yaw if old is None else float(old)
        near = min((v-p for v in others), key=np.linalg.norm, default=None)
        if radius > .565:
            # Tilt the tool toward the block, keeping the wrist closer to
            # the shoulder. A near-vertical pose here can exhaust reach.
            pitch = 40. if radius > .62 else 48.
            yaw = np.clip(np.degrees(np.arctan2(p[1]-(-.52518 if a else .00682),
                                                p[0]+.32165)), -65.,65.)
        elif near is not None and np.linalg.norm(near) < .095:
            yaw = 0. if abs(near[0]) > abs(near[1]) else sign*90.
            pitch = 62. if radius > .49 else 76.
        else:
            yaw = sign*90. if abs(old_yaw) < 45. else 0.
            pitch = 56. if radius > .47 else 72.
        if previous is not None:
            prior = np.asarray(previous,float).ravel()[:2]
            if prior.shape == (2,) and np.isfinite(prior).all():
                delta = p-prior
                # Only small, repeatable displacements warrant correction.
                if np.linalg.norm(delta) <= .026:
                    adjust = np.clip(.15*delta, -.0025,.0025)
    point = p.copy()
    if pitch < 80:
        point[0] -= .003
    elif yaw == 105:
        point[1] += .004
    elif abs(yaw) == 90:
        point[1] += .0015*(1 if a else -1)
    return point+adjust, float(pitch), float(yaw), adjust


def _route(last, home, point, goal, pitch, yaw, u, c, switched):
    pickup, carry, back = windows(u)
    approach, squeeze = {70:(20,5),65:(15,5),55:(10,0)}[pickup]
    if switched and squeeze:
        approach += squeeze
        squeeze = 0
    steps = profile(grab(point,pitch,yaw,close=1.90),[approach,10,0,10,squeeze,15,10])
    tilt, az = 65., 0.
    if switched:
        # Preserve the same placement target. Tilt toward the opposite side
        # when a cross-table transfer cannot use the default forward wrist.
        a = int(c == 1)
        if _radius(goal,a) > .56:
            tilt = 41.
            az = float(np.degrees(np.arctan2(goal[1]-(-.52518 if a else .00682),
                                             goal[0]+.32165)))
    steps += profile(place(goal,yaw=az,tilt=tilt,close=1.90,z=-.184),
                     [carry,5,0,5,0,5])
    steps += [("retreat",back-15,home)]
    motion = np.stack([x for _,x in path(last,[v for v in steps if v[1]])])
    if c != 2:
        n = back-10
        motion[-n:,2] += .001*raise_mm(50*np.arange(1,n+1)/n)
    motion = motion.reshape(-1,5,7)
    if c == 2 and not switched:
        return trajectory(motion,goal,home,u,"parallel")
    return motion,(pickup,carry,back)


class Retry61:
    """3 active view, 4 changed grasp, 5 changed grasp with arm selection."""

    def __init__(self, choice, c, q, last, home, goal, base, why, context):
        self.c, self.choice, self.start = int(c), int(choice), int(q)
        self.u = self.start-4-28*self.c
        if c not in (0,1,2) or choice not in (3,4,5) or not 23 <= self.u <= 32:
            raise ValueError("expected c=0..2, choice=3..5 and u=23..32")
        self.why = why
        self.context = dict(context or {})
        self.prior = list(self.context.pop("history", []) or [])[-3:]
        self.home = _body(home).copy()
        self.goal = np.asarray(goal,dtype=float).reshape(-1)[:2].copy()
        if self.goal.shape != (2,) or not np.isfinite(self.goal).all():
            raise ValueError("expected finite placement XY")
        self.original = self.arm = int(c != 1)
        self.end = 60 if c == 0 else 118
        self.lengths = windows(self.u)
        self.cost = 20+sum(self.lengths)
        if self.start+self.cost//5 > self.end:
            raise ValueError("insufficient time")
        original = _sl(self.original)
        self.view = _clear_view(_body(last)[original], self.home[original], self.original)
        self.frames = []
        self.target = None
        self.switched = False
        self.reason = "observing"
        self.next_q = self.start

    def _select(self, q, point, state, nominal):
        if self.choice != 5:
            return "same_arm"
        other = 1-self.original
        sl = _sl(other)
        isolated = bool(self.context.get("isolated"))
        if not isolated:
            if self.c != 2 or q < self.context.get("other_busy_until",0):
                return "reserved"
            # Only an arm that has opened and returned may be borrowed.
            if (state[sl][6] < 3.5 or np.min(nominal[:,sl][:,6]) < 3.5
                    or np.linalg.norm(tcp(state[sl])-tcp(self.home[sl])) > .090
                    or np.max(np.linalg.norm(tcp(nominal[:,sl])-tcp(self.home[sl]),axis=1)) > .060):
                return "occupied"
        limit = .80 if isolated else .715
        if max(_radius(point,other),_radius(self.goal,other)) > limit:
            return "outside_reach"
        self.arm, self.switched = other, True
        return "isolated_switch" if isolated else "available_switch"

    def _plan(self, q, state, last, nominal):
        found = locate61(self.frames, self.c, self.prior)
        sl = _sl(self.original)
        if found is None:
            self.reason = "unconfirmed"
            self.cost = 50
            self.motion = interpolate(last[sl],self.home[sl],30).reshape(-1,5,7)
            return
        p, source, n = found
        self.reason = self._select(q,p,state,nominal)
        others = []
        for color in range(3):
            if color != self.c:
                v = locate61(self.frames,color)
                if v is not None:
                    others.append(v[0])
        point,pitch,yaw,shift = _aim(p,self.arm,self.c,others,self.context,self.choice>=4)
        self.target = dict(camera=[*p.tolist(),-.220],tip=point.tolist(),pitch=pitch,yaw=yaw,
                           arm=self.arm,source=source,views=n,adjust_mm=(shift*1000).tolist())
        if self.switched:
            # Release ownership of the displaced arm only after stowing it.
            self.stow = interpolate(last[sl],self.home[sl],25).reshape(-1,5,7)
        a = _sl(self.arm)
        self.motion,self.lengths = _route(last[a], self.home[a], point,self.goal,pitch,yaw,
                                            self.u,self.c,self.switched)
        if self.cost != 20+5*len(self.motion):
            raise RuntimeError("motion clock")

    def step(self, q, history, last, nominal, state):
        if q != self.next_q:
            raise ValueError("call once per consecutive packet")
        self.next_q += 1
        last, state = _body(last), _body(state)
        cmd = np.asarray(nominal,dtype=float).copy()
        if cmd.shape != (5,14) or not np.isfinite(cmd).all():
            raise ValueError("expected finite dual-arm packet")
        k = int(q-self.start)
        if 1 <= k <= 4:
            self.frames.append(np.asarray(history[-1]).copy() if len(history) else None)
        if k == 4:
            self._plan(q,state,last,cmd)
        owned = []
        if q < self.end:
            owned.append(self.original)
            sl = _sl(self.original)
            if k < 4:
                cmd[:,sl] = self.view[k]
            else:
                if self.switched:
                    owned.append(self.arm)
                    cmd[:,sl] = self.stow[k-4] if k-4 < len(self.stow) else self.home[sl]
                sl = _sl(self.arm)
                cmd[:,sl] = self.motion[k-4] if k-4 < len(self.motion) else self.home[sl]
        note = dict(c=self.c,start=self.start,u=self.u,why=self.why,k=k,
                    target=self.target,windows=self.lengths,arm=self.arm,switched=self.switched,
                    selection=self.reason)
        meta = dict(c=self.c,start=self.start,choice=self.choice,step=k,cost=self.cost,
                    arm=self.arm,arms=owned,switched=self.switched,selection=self.reason)
        return cmd,note,meta
