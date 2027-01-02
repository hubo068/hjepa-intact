"""Revision C. Recheck moving targets and lift clear during overlapping retreats."""
import numpy as np

from hl_b import Rule as Previous
from hl_policy import ARM, START, detect, interpolate, locate


def displaced(initial, first, second):
    if first is None or second is None or np.linalg.norm(first-second) > .014:
        return None
    point = (first+second)/2
    if .018 < np.linalg.norm(point-initial) < .135:
        return point
    return None


class Rule(Previous):
    def __init__(self, home):
        super().__init__(home)
        self.initial = {}

    def find(self, c):
        self.initial[c] = super().find(c)
        return self.initial[c]

    def tune(self, arm, pick, paper):
        xy, dst, pitch, yaw, depth, pinch = super().tune(arm, pick, paper)
        # If a neighbour is in the closing path along y, close across x.
        # Keep the radial reach posture for distant pickups.
        radius = np.linalg.norm(pick-[-.32165, -.52518 if arm else .00682])
        if .47 < radius < .59 and self.initial:
            active = next(reversed(self.initial))
            others = [locate(self.history[-2:], j, 0) for j in range(3) if j != active]
            for other in others:
                if other is not None:
                    dx, dy = np.abs(other-pick)
                    if dx < dy and np.hypot(dx, dy) < .065:
                        pitch, yaw = 55, 90*(2*arm-1)
        return xy, dst, pitch, yaw, depth, pinch

    def adjust(self, c, u, measured, last, packet):
        if 39 <= u < 49 and c+1 < len(self.plans) and self.plans[c+1] is not None:
            # The V054 clearance58 profile. Retain the separation guard downstream.
            t = (u-39)*5+np.arange(1,6)
            ramp = np.clip(np.minimum(t/20., (50-t)/15.), 0., 1.)
            packet[:,2] += .115*np.sin(np.pi*.5*ramp)**2
        return packet

    def step(self, q, front, state, last):
        out, row = super().step(q, front, state, last)
        for c, at in enumerate(START):
            u = q-at
            if u not in (2, 3) or self.plans[c] is None:
                continue
            if self.history[-1] is None:
                self.history[-1] = detect(front)
            if u == 2:
                continue
            old, paper = self.initial[c]
            points = [locate([obs], c, 0) for obs in self.history[-2:]]
            pick = displaced(old, *points)
            row["recheck"] = dict(color=c, points=[None if p is None else p.tolist() for p in points],
                                  updated=None if pick is None else pick.tolist())
            if pick is None:
                continue
            arm = ARM[c]
            hand = slice(7*arm, 7*arm+7)
            plan = self.plan(arm, pick, paper, last[hand], self.home[hand])
            # Rejoin at the original above-target deadline, from the last sent pose.
            plan[u:7] = interpolate(last[hand], plan[6, -1], (7-u)*5).reshape(7-u, 5, 7)
            self.plans[c] = plan
            out[:, hand] = plan[u]
        return out, row


class TrackingRule(Rule):
    """Check front RGB on every five-step approach packet. No event or scene input.

    On visual loss, open the hand and return to a known clear view. During
    the final, self-occluded descent only, coast on a recently confirmed point.
    Every start of closure requires a measured tool position within tolerance.
    """
    XY = .006
    Z = .005
    FRESH = 8     # packets after the last reliable observation, including descent
    LIMIT = 21    # leave the original transport, release and return enough time

    def __init__(self, home):
        super().__init__(home)
        self.tracks = {}

    @staticmethod
    def tip(p):
        pitch, yaw = p[4:6]
        return p[:3] + .154*np.array([np.cos(pitch)*np.cos(yaw),
                                      np.cos(pitch)*np.sin(yaw), -np.sin(pitch)])

    @staticmethod
    def route(start, end, minimum=2):
        # Bound the peak speed of the raised-cosine interpolation.
        count = max(minimum, int(np.ceil(np.pi*np.linalg.norm(end[:3]-start[:3])/(2*.026*5))))
        return list(interpolate(start, end, 5*count).reshape(count,5,7))

    def aligned(self, measured, target, age, pending):
        err = self.tip(measured)-target
        xy, z = float(np.linalg.norm(err[:2])), float(abs(err[2]))
        ok = age <= self.FRESH and not pending and xy <= self.XY and z <= self.Z
        return bool(ok), xy, z

    def _observe(self, c, q, measured, tr):
        obs = self.history[-1]
        p = locate([obs],c,0)
        if p is not None and obs[c,0,2] < .77:
            p = None
        tr["updated"] = False
        if p is None:
            tr["miss"] += 1
            tr["previous"] = None
            return None
        last = tr["previous"]
        tr.update(miss=0,previous=p)
        delta = np.linalg.norm(p-tr["target"])
        consistent = last is not None and np.linalg.norm(p-last) <= .007
        if delta <= .005:
            tr.update(seen=q,pending=False)
        elif consistent and delta < .135:
            tr.update(target=(p+last)/2,seen=q,pending=False,updated=True)
        else:
            tr["pending"] = True
        # Save the observed arm pose, not the command which is ahead of it.
        if consistent and not tr["pending"]:
            tr["view"] = measured.copy()
            tr["view"][6] = 4.5
            if tr["mode"] == "search" and not tr["path"]:
                tr["mode"] = "replan"
        return p

    def _approach(self, q, c, u, measured, last, tr):
        visible = self._observe(c,q,measured,tr)
        arm, target = ARM[c], tr["target"]
        age = q-tr["seen"]
        if tr["updated"]:
            self.plans[c] = self.plan(arm,target,self.initial[c][1],last,self.home[7*arm:7*arm+7])
            if tr["mode"] != "search":
                tr["mode"] = "replan"
        plan = self.plans[c]
        above, down = plan[6,-1], plan[9,-1]
        goal = np.r_[target,self.tip(down)[2]]
        ready, xy, z = self.aligned(measured,goal,age,tr["pending"])
        # On approach the table must stay observable. A confirmed second view
        # permits a bounded occlusion as the fingers descend over the cube.
        lost = tr["miss"] >= 2 and tr["mode"] == "reach"
        if tr["mode"] != "search" and (lost or age > self.FRESH or
                (tr["pending"] and (visible is None or u >= 7))):
            tr.update(mode="search",path=self.route(last,tr["view"]),previous=None,
                      searches=tr["searches"]+1,wait=0)
        if tr["mode"] == "replan":
            path = []
            origin = last
            if self.tip(last)[2] < self.tip(above)[2]-.012:
                origin = last.copy()
                origin[2] += self.tip(above)[2]-self.tip(last)[2]
                path.extend(self.route(last,origin))
            path.extend(self.route(origin,above))
            path.extend(self.route(above,down))
            tr.update(mode="approach",path=path)
        close = False
        if tr["mode"] == "reach" and u >= 7:
            tr.update(mode="approach",path=list(plan[7:10]))
        if tr["mode"] == "reach":
            packet = plan[u].copy()
        elif tr["path"]:
            packet = tr["path"].pop(0)
        elif tr["mode"] == "search":
            tr["wait"] += 1
            if tr["wait"] >= 3 and visible is None:
                tr["path"] = self.route(last,tr["start"],minimum=3)
                tr["wait"] = 0
            packet = np.tile(last,(5,1))
        elif ready:
            # Start the original squeeze only here. Absorb delays in the two
            # stationary holds, never by skipping the lift or opening early.
            skip = min(5,max(0,u-11))
            tail = np.concatenate((plan[11:18],plan[18+skip:]))
            tr.update(mode="close",closed=u,skip=skip,tail=tail)
            packet, close = tail[0].copy(), True
        else:
            packet = np.tile(down,(5,1))
        if not close:
            if u >= self.LIMIT:
                tr["mode"] = "abort"
                up = last.copy()
                up[2] += max(0.,-.145-self.tip(last)[2])
                tr["path"] = self.route(last,up)+self.route(up,tr["start"],minimum=8)
                packet = tr["path"].pop(0)
            packet[:,6] = 4.5
        row = dict(color=c,step=q*5,mode=tr["mode"],visible=visible is not None,
                   point=None if visible is None else visible.tolist(),target=target.tolist(),
                   updated=tr["updated"],xy_mm=xy*1000,z_mm=z*1000,age=age,
                   pending=tr["pending"],close=close,searches=tr["searches"])
        return packet,row

    def step(self,q,front,state,last):
        # Keep B's dispatch and C's collision avoidance. Replace only C's
        # two-frame recheck and the time-based start of the close sequence.
        out,row = Previous.step(self,q,front,state,last)
        for c,(at,arm) in enumerate(zip(START,ARM)):
            u = q-at
            if self.plans[c] is None or not 0 <= u < len(self.plans[c]):
                continue
            hand = slice(7*arm,7*arm+7)
            measured, prev = state[hand],last[hand]
            if u == 0:
                self.tracks[c] = dict(mode="reach",target=self.initial[c][0].copy(),
                    previous=None,seen=q,pending=False,miss=0,view=prev.copy(),
                    start=prev.copy(),path=[],searches=0)
            tr = self.tracks[c]
            if tr["mode"] == "close":
                i = u-tr["closed"]
                idx = i+11+(tr["skip"] if i >= 7 else 0)
                packet = tr["tail"][min(i,len(tr["tail"])-1)].copy()
                out[:,hand] = self.adjust(c,idx,measured,prev,packet)
            elif tr["mode"] == "abort":
                out[:,hand] = tr["path"].pop(0) if tr["path"] else tr["start"]
            else:
                if self.history[-1] is None:
                    self.history[-1] = detect(front)
                out[:,hand],row["tracking"] = self._approach(q,c,u,measured,prev,tr)
        return out,row
