"""Explicit task relations and bounded, reusable steps for sort_blocks."""
from dataclasses import dataclass
import numpy as np
from control45 import tasks
from control44 import target
from sort04 import COLORS


@dataclass(frozen=True)
class Job:
    color:int
    arm:int
    leg:str
    correction:bool=False

    def goal(self,goals):
        if self.leg=='handoff':return np.array([0.,-.225])
        return target(goals,self.color,self.arm)

    def describe(self):
        c=COLORS[self.color]
        return dict(object=c,destination='table' if self.leg=='handoff' else c+'_paper',
                    relation='on',arm=int(self.arm),leg=self.leg,correction=self.correction)


def plan(goals,skills):
    base=tasks(goals,'geometry')
    if skills and base[0][2]=='handoff':
        # Try the one-grasp route for a central close pair when the measured
        # source is within the forward reach of the destination arm.
        p=goals[0,0]
        if np.hypot(p[0]+.32165,p[1]+.52518)<.55:
            base=tasks(goals,'direct')
    return [Job(int(c),int(a),leg) for c,a,leg in base]


def choose_pose(p,a,c,others,leg,variant,retry,skills):
    from control45 import attitude
    if skills and retry and leg not in ('handoff','receive'):
        radius=np.hypot(p[0]+.32165,p[1]-(-.52518 if a else .00682))
        # Explicit recovery skill chooses a new approach orientation.
        if radius>.60:return 45,60 if a else -60
    return attitude(p,a,c,others,leg,variant,retry)


class SkillBook:
    def __init__(self):
        self.active=None
        self.steps=0
        self.completed=set()
        self.pending={}
        self.corrections=set()

    def enter(self,ctrl,name):
        if self.active==name:return
        ctrl.event('skill',name=name,previous=self.active)
        self.active=name
        self.steps+=1
