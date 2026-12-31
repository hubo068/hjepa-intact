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
