"""Measured-state conditioning for bounded within-packet motion only."""
import numpy as np
from actor43 import DIMS, TAU, shape_block
from phase04 import STAGES

MOTION={'approach':'approach','descend':'approach','lift':'lift','carry':'transport',
        'lower':'place','clear':'retract','retreat':'retract','back':'retract','rise':'retract'}
GEOMETRIC=('geometry','rules')
LINEAR=('endpoint','headonly','noactor')


def bounded(start,velocity,end,arm,actor=None):
    """Keep the action endpoints and the gripper and orientation profiles untouched."""
    line=start+TAU*(end-start)
    line[-1]=end
    if actor is None:return line
    # Remove actor offset and linear drift; compare the predicted curvature
    # against endpoint interpolation. Keep the idle arm on its original plan.
    pred=np.asarray(actor,float)
    if pred.shape!=(5,8) or not np.isfinite(pred).all():raise ValueError('invalid prediction')
    residual=pred-(pred[:1]+np.linspace(0,1,5)[:,None]*(pred[-1:]-pred[:1]))
    return shape_block(start,velocity,line,line+residual)


def command(ctrl,stage,reference):
    cmd=np.array(reference,dtype=float,copy=True)
    if cmd.shape!=(5,14) or not np.isfinite(cmd).all():raise ValueError('invalid command')
    start=ctrl.state.flatten()[DIMS] if ctrl.sent is None else ctrl.sent[DIMS]
    end=cmd[-1,DIMS].copy()
    a=ctrl.arm
    active=slice(3*a,3*a+3)
    if (ctrl.method not in GEOMETRIC and stage in MOTION and
        np.linalg.norm((end-start)[active])>1e-7):
        actor=None
        meta={}
        if ctrl.method not in LINEAR:
            phase='carry' if stage in ('carry','lower') else 'grasp'
            ctx=ctrl.memory.context(a,ctrl.color,phase)
            branch={'reset':0,'history':1}.get(ctrl.method,2)
            if ctrl.skills:
                channel=ctx['signal'][2]
                channel[24:31]=np.eye(7)[STAGES.index(MOTION[stage])].tolist()
                channel[36]=1.
            # The frozen real actor saw 5/20 s intervals, the simulator 5/30 s.
            # Express the measured backward difference over the training interval.
            obs=np.array(ctx['state'])
            prev=np.array(ctx['prev'])
            prev[DIMS]=obs[DIMS]+1.5*(prev[DIMS]-obs[DIMS])
            ctx['prev']=prev.tolist()
            blocks=np.array(ctrl.advisor.forward(ctx,ctrl.frame_bytes)['blocks'])
            actor=blocks[branch]
            meta=dict(branch=branch,history_effect_mm=float(abs(blocks[1,:,:6]-blocks[0,:,:6]).mean()*1000),
                      task_effect_mm=float(abs(blocks[2,:,:6]-blocks[1,:,:6]).mean()*1000),
                      actor=actor.tolist())
        shaped=bounded(start,ctrl.velocity,end,a,actor)
        line=bounded(start,ctrl.velocity,end,a)
        cmd[:,DIMS[active]]=shaped[:,active]
        ctrl.event('motion',primitive=stage,axis_mm=float(abs(shaped[:,active]-line[:,active]).max()*1000),
                   reference=np.array(reference)[:,DIMS[active]].tolist(),**meta)
    if not np.array_equal(cmd[-1],reference[-1]):raise RuntimeError('endpoint changed')
    ctrl.sent=cmd[-1].copy()
    ctrl.velocity=cmd[-1,DIMS]-cmd[-2,DIMS]
    return cmd
