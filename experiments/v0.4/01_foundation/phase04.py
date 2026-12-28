"""Causal motion and grasp candidates for 4 Hz ManipArena real observations.

States use raw end_pose [xyz, rpy, grip] per arm. The confidence channels are
heuristic support scores. No stage, including release, certifies task success.
"""
from collections import deque

import numpy as np


STAGES = ("approach", "grasp", "lift", "transport", "place", "release", "retract")
COLORS = ("red", "yellow", "green")  # scene04 row order
ARMS = ("left", "right")
PHASE_DIM = 16

# Real demonstrations only. Active training grippers have p05 <= .139 and
# p95 >= 1.036. A fixed hysteresis band avoids computing per-episode quantiles
# from future frames and allows the grip value to fall while retaining a block.
CLOSE = .72
OPEN = .30
LIFT = .018


def _color(scores):
    order = np.argsort(scores)
    a, b = int(order[-1]), int(order[-2])
    if scores[a] < .40 or scores[a] - scores[b] < .12:
        return None
    return a


class _Arm:
    def __init__(self, name):
        self.name = name
        self.prev = None
        self.motion = 0.
        self.wrist = deque(maxlen=3)
        self.closed = False
        self.open_seen = False
        self.released = -100
        self.stage = None
        self.label = None
        self.follow = self.raised = False

    def step(self, tick, pose, wrist, scene, seen_blocks, events):
        p, grip = pose[:3], pose[6]
        if self.prev is not None:
            self.motion = .35*self.motion + .65*float(np.linalg.norm(p-self.prev))
        self.prev = p.copy()
        self.wrist.append(wrist.copy())
        votes = np.maximum.reduce(self.wrist)
        new = grip >= CLOSE and not self.closed and self.open_seen
        if new:
            self.closed = True
            self.start = tick
            self.low = p.copy()
            self.peak = self.dz = 0.
            self.label = None
            self.color_score = 0.
            self.raised = self.follow = False
            self.hits = 0
            self.moved = 0.
        if grip <= OPEN:
            self.open_seen = True
        was_closed = self.closed
        prior = self.stage
        if self.closed:
            # Lock target near closure. Later large same-color paper regions
            # should not switch the candidate block identity during placement.
            if self.label is None and tick-self.start <= 1:
                self.label = _color(votes)
                if self.label is not None:
                    self.color_score = float(votes[self.label])
            if not self.raised and p[2] < self.low[2]:
                self.low = p.copy()
            self.dz = float(p[2]-self.low[2])
            self.peak = max(self.peak,self.dz)
            self.moved = max(self.moved,float(np.linalg.norm(p[:2]-self.low[:2])))
            if grip <= OPEN:
                self.closed = False
                self.released = tick
                self.stage, support = "release", .9
            elif self.dz < LIFT and not self.raised:
                self.stage, support = "grasp", .80 if new else .55
            else:
                if not self.raised:
                    self.stage, support = "lift", .80
                    self.raised = True
                elif self.peak-self.dz >= .013 and self.moved >= .025:
                    self.stage, support = "place", .65
                elif self.moved >= .025:
                    self.stage, support = "transport", .75
                else:
                    self.stage, support = "lift", .60
                # Two consecutive raised observations with the same color
                # between the fingers. This is still vulnerable to occlusion
                # and same-color backgrounds, so retain it as weak evidence.
                current = _color(wrist)
                self.hits = self.hits+1 if (current is not None and current == self.label
                                        and self.dz >= LIFT) else 0
        else:
            self.label = None
            self.color_score = 0.
            if tick-self.released <= 3 and self.motion > .003:
                self.stage, support = "retract", .55
            elif self.motion > .003 and self.open_seen:
                self.stage, support = "approach", .45
                self.label = _color(votes)
                if self.label is not None:
                    self.color_score = float(votes[self.label])*.70
            else:
                self.stage, support = None, 0.
        follow_event = was_closed and self.closed and not self.follow and self.hits >= 2
        if follow_event:
            self.follow = True
        color = COLORS[self.label] if self.label is not None else None
        has_block = color is not None and tick-seen_blocks[self.label] <= 5
        has_paper = color is not None and scene[self.label,1,2] >= .5
        record = dict(arm=self.name,stage=self.stage,color=color,
                      stage_conf=float(support),color_conf=self.color_score,
                      paper_visible=bool(has_paper),recent_block=bool(has_block),
                      lifted=bool(was_closed and self.raised), follow=bool(was_closed and self.follow),
                      duration=tick-self.start if was_closed else 0,
                      dz=self.dz if was_closed else 0.)
        if was_closed:
            names = [self.stage] if self.stage != prior else []
            if follow_event:
                names.append("follow")
            for name in names:
                events.append(dict(record,event=name,tick=tick,frame=tick*5))
        return record


class PhaseTracker:
    """Call reset at every episode boundary. Feed a new observation every 5 frames.

    Returned float32 channels are stage [0:7], color [7:10], arm [10:12],
    stage/color/arm support [12:15], and simultaneous closed grippers [15].
    Unknown categories use all zeros. Both arm records remain in last['arms'].
    Events refer to the nominal 20 Hz frame if tracking began at frame 0.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.arms = [_Arm(name) for name in ARMS]
        self.seen_blocks = np.full(3,-100,dtype=np.int64)
        self.events = []
        self.last = {}
        self.tick = 0

    def step(self, state, scene, wrists):
        s,d,w = [np.asarray(x,dtype=np.float64) for x in (state,scene,wrists)]
        if (s.shape != (14,) or d.shape != (3,2,3) or w.shape != (2,3)
                or not all(np.isfinite(x).all() for x in (s,d,w))):
            raise ValueError("Expected finite [14], [3,2,3] and [2,3] inputs")
        if np.any((w<0)|(w>1)) or np.any((d[:,:,2]<0)|(d[:,:,2]>1)):
            raise ValueError("Detector scores must be in [0, 1]")
        self.seen_blocks[d[:,0,2]>=.5] = self.tick
        records = [a.step(self.tick,p,w[j],d,self.seen_blocks,self.events)
                   for j,(a,p) in enumerate(zip(self.arms,s.reshape(2,7)))]
        both = all(a.closed for a in self.arms)
        rank = {"release":4,"grasp":3,"lift":3,"transport":3,"place":3,
                "approach":1,"retract":1,None:0}
        priority = [rank[r["stage"]] for r in records]
        motion = [a.motion for a in self.arms]
        primary = max(range(2),key=lambda j:(priority[j],motion[j]))
        ambiguous = both or (priority[0]==priority[1] and min(motion)>.7*max(motion))
        x = np.zeros(PHASE_DIM,dtype=np.float32)
        x[15] = float(both)
        if priority[primary] and not ambiguous:
            r = records[primary]
            x[STAGES.index(r["stage"])] = 1.
            if r["color"] is not None:
                x[7+COLORS.index(r["color"])] = 1.
            x[10+primary] = 1.
            x[12:15] = (r["stage_conf"],r["color_conf"],.95 if priority[primary]>=3 else .55)
        else:
            r = dict(stage=None,color=None,arm=None,stage_conf=0.,color_conf=0.,
                     lifted=False,follow=False,duration=0,dz=0.,recent_block=False,paper_visible=False)
        self.last = dict(r,tick=self.tick,frame=self.tick*5,arm_conf=float(x[14]),both=both,
                         ambiguous=ambiguous,arms=records)
        self.tick += 1
        return x
