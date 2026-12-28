"""Slot-local causal memory. Only camera detections, measured arms and sent commands."""
from collections import deque
import numpy as np
from phase04 import PhaseTracker,STAGES
from sort04 import backproject
from worker45 import physical, tcp, SENSORS, ACTOR
from actor43 import _model_input

HIST=('dz5','dxy5','dgap5','gap_min','gap_max','wrist_change','wrist_peak','motion_span')+STAGES
TASK=('red','yellow','green','right','match','competitor','match_delta','paper_seen','target_dx','target_dy','source_seen')
MODES=('reset','history','task','noactor')
def names(mode):
    if mode not in MODES: raise ValueError(mode)
    return SENSORS + (() if mode=='reset' else HIST) + (TASK if mode in ('task','noactor') else ()) + (() if mode=='noactor' else ACTOR)

def grip_for_phase(raw):
    return np.clip((4.5-np.asarray(raw))/2.6,0,1)

class Memory:
    def __init__(self):
        self.tracker=PhaseTracker()
        self.trace=deque(maxlen=5)
        self.papers=[deque(maxlen=3) for _ in range(3)]
        self.home=None
        self.q=-1

    def observe(self,q,state,det,wrist,last):
        if q!=self.q+1:raise ValueError('discontinuous observation')
        state=np.asarray(state,float).reshape(2,7)
        det=np.asarray(det,float)
        wrist=np.asarray(wrist,float)
        if self.home is None:self.home=state.ravel().copy()
        pose=state.copy()
        pose[:,6]=grip_for_phase(state[:,6])
        self.phase=self.tracker.step(pose.ravel(),det,wrist)
        self.q=q
        for c in range(3):
            if det[c,1,2]>=.45:
                self.papers[c].append(backproject(det[c,1,:2],-.233))
        gap=np.zeros(2) if last is None else state[:,6]-np.array(last).reshape(2,7)[:,6]
        self.trace.append((state.copy(),det.copy(),wrist.copy(),gap))
        self.scene=np.r_[det.flatten(),wrist.flatten()]
        return self.phase

    def context(self,a,c,phase):
        if len(self.trace)<2:raise ValueError('need two measurements')
        if a not in (0,1) or c not in (0,1,2) or phase not in ('grasp','carry'):raise ValueError('bad goal')
        state,det,wrist,gap=self.trace[-1]
        prev=self.trace[-2][0]
        p=tcp(state[a])
        delta=p-tcp(prev[a])
        gaps=np.clip([x[3][a]*1000 for x in self.trace],-.1,2.5)
        vis=np.array([x[2][a] for x in self.trace])
        last=vis[-1]
        hist=np.r_[delta[2],np.linalg.norm(delta[:2]),gaps[-1]-gaps[-2],
                   gaps.min(),gaps.max(),last.max()-vis[-2].max(),vis.max(),
                   np.linalg.norm(p-tcp(self.trace[0][0][a])),self.phase[:7]]
        dest=np.median(self.papers[c],axis=0) if self.papers[c] else p[:2]
        task=np.r_[np.eye(3)[c],a,last[c],np.delete(last,c).max(),last[c]-vis[-2,c],
                   det[c,1,2],dest-p[:2],det[c,0,2]]
        typed=self.phase.copy()
        typed[7:10]=np.eye(3)[c]
        typed[10:12]=np.eye(2)[a]
        typed[13:15]=1.
        # A repeated current observation is the reset ablation; all three branches
        # use identical current simulator detections and the same frozen image encoder.
        return dict(q=self.q,arm=int(a),color=int(c),phase=phase,gap=float(gap[a]),
                    wrist=last.tolist(),state=state.flatten().tolist(),home=self.home.tolist(),
                    prev=prev.flatten().tolist(),history=hist.tolist(),task=task.tolist(),
                    signal=np.stack([np.r_[self.scene,pv] for pv in
                            (np.zeros(16),self.phase,typed)]).tolist())

def physical_inputs(images,ctx):
    base=physical(images,np.asarray(ctx['state']),ctx['arm'],ctx['gap'],ctx['phase'],ctx['wrist'])
    return np.r_[base,ctx['history'],ctx['task']]

def vector(mode,base,actions=None):
    n=len(names(mode))-(0 if mode=='noactor' else len(ACTOR))
    x=np.asarray(base[:n])
    if mode!='noactor':
        x=np.r_[x,actions[MODES.index(mode)]]
    if len(x)!=len(names(mode)) or not np.isfinite(x).all():raise ValueError(mode)
    return x
