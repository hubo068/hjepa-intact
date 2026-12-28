"""Shared V0.5.3 packet interface: native time, visual displacement and hold."""
import numpy as np
import torch
from torch import nn
from net53 import Goal53,sha
from space53 import features,tools,action_label,decode,SCALE,FEATURES,NEUTRAL

GROUPS=('Full','Head','BC','Mean')
EXTRA=26+2+2+1+3+3
SHIFT=.05  # supervision unit for visual target revision, metres
LIMIT=.004 # per-axis projection about the measured visual target
HOLD=.015  # position unit for end-of-lift increments, metres

def packet(d):
    """Map variable approach time onto the legacy 8+16 clock for initialization."""
    A,u,retry=[np.asarray(d[k],int) for k in ('A','u','retry')]
    if (not np.all(np.isin(A,[7,10])) or not np.all(np.isin(retry,[0,1]))
            or np.any(u<0) or np.any(u>=A+16)):
        raise ValueError('inadmissible clock')
    k=np.where(u<A,np.rint(7*u/(A-1)).astype(int),8+u-A)
    state,base,goal=[np.asarray(d[s],np.float32) for s in ('state','base','target')]
    previous=features(k+4,d['color'],goal,state)
    delta=(goal-base)/SHIFT
    context=np.column_stack([np.eye(26)[u],np.eye(2)[(A==10).astype(int)],np.eye(2)[retry],
                            d['visible'],delta,(base-NEUTRAL)/[.1,.2,.1]]).astype('float32')
    return previous,context,delta

def labels(d):
    """Five right-hand labels relative to current visual goal, or hand during checks."""
    a=action_label(d['y'],d['target'])
    hold=d['u']>=d['A']+11
    if hold.any():
        now=tools(d['state'][hold,7:])
        tip=tools(d['y'][hold,:,7:])
        a[hold,:,:3]=(tip[:,:,:3]-now[:,None,:3])/HOLD
    return a

def world(d,pred,delta):
    """No reference poses: measured TCP at packet start is the hold origin."""
    latest=np.asarray(d['target'],float)
    unconstrained=d['base']+np.asarray(delta,float)*SHIFT if delta is not None else latest.copy()
    origin=latest+np.clip(unconstrained-latest,-LIMIT,LIMIT)
    hold=d['u']>=d['A']+11
    frame=origin.copy()
    values=np.array(pred,float,copy=True)
    if hold.any():
        frame[hold]=tools(d['state'][hold,7:])[:,:3]
        values[hold,:,:3]*=HOLD/SCALE
    return decode(values,frame),origin,unconstrained

def template(d):
    """Average labels by approach length, attempt and actual packet number."""
    y=labels(d)
    rows=np.zeros((2,2,26,5,7),dtype=np.float32)
    counts=np.zeros((2,2,26),dtype=np.int64)
    missing=[]
    for a,A in enumerate((7,10)):
        for r in (0,1):
            for u in range(A+16):
                mask=(d['A']==A)&(d['retry']==r)&(d['u']==u)
                counts[a,r,u]=mask.sum()
                if not mask.any():
                    missing.append((A,r,u))
                    mask=(d['A']==A)&(d['u']==u)
                if not mask.any():raise ValueError(('no training labels for speed',A,u))
                rows[a,r,u]=y[mask].mean(0)
    return rows,counts,missing

def lookup(t,d):
    return t[(d['A']==10).astype(int),d['retry'].astype(int),d['u'].astype(int)]

class Model(nn.Module):
    def __init__(self,bc=False):
        super().__init__()
        self.core=Goal53(bc)
        self.context=nn.Linear(EXTRA,FEATURES,bias=False)
        nn.init.zeros_(self.context.weight)
        # A separate calibrated displacement readout, supervised only by camera targets.
        self.relocalize=nn.Sequential(nn.Linear(7,48),nn.GELU(),nn.Linear(48,3))

    def forward(self,ctrl,z,anchor,prev,x,canonical,context):
        revision=self.relocalize(context[:,-7:])
        out=self.core(ctrl,z,anchor,prev,x,canonical+self.context(context))
        return out,revision

def restore(ctrl,ck):
    if ck['version']!='v053' or ck['group'] not in GROUPS[:-1]:
        raise ValueError('invalid V0.5.3 checkpoint')
    model=Model(ck['group']=='BC').to(next(ctrl.parameters()).device)
    model.load_state_dict(ck['net'],strict=True)
    ctrl.actor.load_state_dict(ck['actor'],strict=True)
    ctrl.action_encoder.load_state_dict(ck['encoder'],strict=True)
    ctrl.eval().requires_grad_(False)
    return model.eval().requires_grad_(False)
