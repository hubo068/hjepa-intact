"""V057. One RGB/rules controller per slot, no access to scene handles or scores."""
import importlib
import time

import numpy as np
from moves43 import pose
from sort04 import backproject, detect, interpolate


START = (4, 32, 60)
ARM = (1, 0, 1)
SPAN = 54


def locate(history, color, kind):
    band = .65 if kind else .45
    points = [backproject(d[color, kind, :2], -.233 if kind else -.220)
              for d in history[-3:] if d[color, kind, 2] >= band]
    if len(points) < (2 if kind else 1):
        return None
    xy = np.median(points, axis=0)
    low, high = (.165, .30) if kind else (.005, .18)
    return xy if low < xy[0] < high and -.64 < xy[1] < .12 else None


def angles(xy, arm):
    # Tilt for a long reach. Keep the grip vertical on the near work surface.
    sign = 2*arm - 1
    radius = np.linalg.norm(xy - [-.32165, -.52518 if arm else .00682])
    if radius > .565:
        return 45, 25 * sign
    if radius > .47:
        return 52, 0
    return 90, 90 * sign


class Rule:
    def __init__(self, home):
        self.home = home.copy()
        self.history = []
        self.papers = [None]*3
        self.plans = [None]*3

    def find(self, c):
        return locate(self.history, c, 0), self.papers[c]

    def tune(self, arm, pick, paper):
        pitch, yaw = angles(pick, arm)
        return pick.copy(), paper - [.033, 0.], pitch, yaw, -.216, 1.90

    def plan(self, arm, pick, paper, start, home):
        xy, dst, pitch, yaw, depth, pinch = self.tune(arm, pick, paper)
        above = pose(xy, -.158, 4.5, pitch, yaw)
        down = pose(xy, depth, 4.5, pitch, yaw)
        grip = pose(xy, depth, pinch, pitch, yaw)
        lift = pose(xy, -.158, pinch, pitch, yaw)
        move = pose(dst, -.156, pinch, 65, 0)
        low = pose(dst, -.184, pinch, 65, 0)
        release = pose(dst, -.184, 4.5, 65, 0)
        clear = pose(dst, -.152, 4.5, 65, 0)
        # Same 30 Hz budget and arm overlap as the project's 590-step evaluation.
        steps = [(7, above), (3, down), (1, down), (2, grip), (1, grip),
                 (4, lift), (5, lift), (9, move), (2, low), (1, low),
                 (2, release), (2, release), (2, clear), (8, home), (5, home)]
        packets = []
        for count, end in steps:
            packets.extend(interpolate(start, end, count*5).reshape(count, 5, 7))
            start = end
        assert len(packets) == SPAN
        return np.stack(packets)

    def adjust(self, c, u, measured, last, packet):
        return packet

    def step(self, q, front, state, last):
        assert q == len(self.history)
        self.history.append(detect(front) if q <= START[-1] else None)
        if q == START[0]:
            self.papers = [locate(self.history, c, 1) for c in range(3)]
        out = np.tile(last, (5, 1))
        row = {}
        for c, (at, arm) in enumerate(zip(START, ARM)):
            u = q-at
            if not 0 <= u < SPAN:
                continue
            hand = slice(7*arm, 7*arm+7)
            if u == 0:
                pick, paper = self.find(c)
                row["dispatch"] = dict(color=c, q=q,
                    pick=None if pick is None else pick.tolist(),
                    paper=None if paper is None else paper.tolist())
                if pick is not None and paper is not None:
                    self.plans[c] = self.plan(arm, pick, paper, last[hand], self.home[hand])
            if self.plans[c] is not None:
                out[:, hand] = self.adjust(c, u, state[hand], last[hand], self.plans[c][u].copy())
        row["targets"] = [x is not None for x in self.plans]
        return out, row


class Controller:
    def __init__(self, d, j, home, dt, gpu):
        variant = j["variant"]
        assert variant in ("A", "B", "C") and abs(dt-1/30) < 1.e-7
        impl = Rule if variant == "A" else importlib.import_module("hl_"+variant.lower()).Rule
        self.slots = [impl(h) for h in home]

    def act(self, q, frames, last):
        commands, logs = [], []
        for rule, (state, images, _), prev in zip(self.slots, frames, last, strict=True):
            before = time.perf_counter_ns()
            cmd, row = rule.step(q, images[0], state, prev)
            row["us"] = (time.perf_counter_ns()-before)/1000
            commands.append(cmd)
            logs.append(row)
        return np.stack(commands), logs

    def close(self):
        pass
