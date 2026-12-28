"""Bounded feedback on the right-hand five-step grasp packet.

Instantiate one EdgeCorrector per simulator slot. Pass each unmodified model
packet, starting no later than u=A, before the environment's interventions and
the common project() safety checks. A new approach or descent resets the state.

State, target and packet use the existing SI/radian controller convention.
Only internal XYZ and diagnostic quantities are in mm. No simulator object
poses, method labels, executed commands or known offsets enter the observer.
"""
import numpy as np

from score51 import _tcp


# First-order response at 30 Hz. Normal descending motions lag the final
# setpoint by over 10 mm, which is not evidence of an off-centre grasp.
RETENTION = .72
XY_LIMIT = 24.
DOWN_LIMIT = 19.
UP_LIMIT = 5.
# Adapt during descent and alignment. The final small update runs during
# initial finger motion; freeze before contact, through the end of the lift.
GAIN = (0., .85, 1.08, .85, .55)
DEAD_XY = (0., 4., 2., 2., 2.)
DEAD_Z = (0., 3.8, 2.5, 2.2, 1.5)
RAMP = (.5-.5*np.cos(np.pi*np.arange(1,6)/5.))[:,None]


def _bounded(v,limit):
    return v*min(1.,limit/max(float(np.linalg.norm(v)),1.e-12))


def _offset(previous,measured,nominal,target,k):
    # During descent use deviation from nominal response. Near the target
    # include the projected camera centre to tolerate local model error. Do
    # not cancel the intentional above-table clearance while still descending.
    error = measured-nominal
    if k>=2:
        error[:2] = .7*error[:2]+.3*(measured[:2]-target[:2])
    if k==4:
        error[2] = .7*error[2]+.3*(measured[2]-target[2]-5.)
    xy = error[:2]
    xy_step = _bounded(GAIN[k]*(xy-_bounded(xy,DEAD_XY[k])),10.)
    dz = error[2]-np.clip(error[2],-DEAD_Z[k],DEAD_Z[k])
    z_step = np.clip(GAIN[k]*dz,-8.,8.)
    # Do not deepen the grasp once the pads already reach the camera's
    # nominal pickup depth. Safety projection still applies after this block.
    z_step = min(z_step,max(0.,measured[2]-target[2]-4.))
    next_xy = _bounded(previous[:2]-xy_step,XY_LIMIT)
    next_z = np.clip(previous[2]-z_step,-DOWN_LIMIT,UP_LIMIT)
    return np.r_[next_xy,next_z]


class EdgeCorrector:
    """Independent history per slot. No parameter or state sharing at runtime."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._target = None
        self._nominal = None
        self._correction = np.zeros(3)
        self._expected = None
        self._frozen = False

    def step(self,state,tgt,cmd,u,A):
        """Return (packet copy, diagnostic dict). Never mutate model inputs.

        state: measured 14-vector; tgt: 3-D visual target; cmd: [5,7] or
        [5,14] raw prediction. u is zero-based within this pickup, and A is
        the approach duration in packets. The second attempt uses the same API.
        """
        s = np.asarray(state,float)
        goal = np.asarray(tgt,float)
        out = np.array(cmd,dtype=float,copy=True)
        if (s.shape!=(14,) or goal.shape!=(3,) or out.shape not in ((5,7),(5,14))
                or not np.isfinite(s).all() or not np.isfinite(goal).all()
                or not np.isfinite(out).all()):
            raise ValueError("Invalid edge feedback observations")
        if A not in (7,10) or u!=int(u) or u<0:
            raise ValueError("Invalid grasp packet clock")
        a, u = int(A),int(u)
        k = u-a
        right = out[:,-7:]
        tip = 1.e3*_tcp(s[None,7:])[0]
        target = 1.e3*goal
        allowed = 1<=k<=10
        if k<0 or k>10:
            self.reset()
        elif k==0:
            self.reset()
            self._target = target.copy()
            self._nominal = tip.copy()
        elif self._expected!=(a,u):
            raise ValueError("Call on every packet from the first descent packet u=A")
        ref = tip.copy() if self._nominal is None else self._nominal.copy()
        prev = self._correction.copy()
        reason = 'inactive'
        if k==0:
            reason = 'observe'
        if allowed:
            if k>=5 or s[13]<3.5:
                self._frozen = True
            if self._frozen:
                reason = 'frozen'
            elif (np.linalg.norm(target-self._target)>10.
                  or np.linalg.norm(tip[:2]-target[:2])>55.
                  or abs(tip[2]-target[2])>95.
                  or np.linalg.norm(tip-ref)>48.):
                # A large re-detection or a tracking discontinuity needs a new
                # approach, not a large lateral motion while the gripper closes.
                reason = 'outside_capture'
            else:
                self._correction = _offset(prev,tip,ref,target,k)
                reason = 'feedback' if np.any(self._correction!=prev) else 'deadband'
        if 0<=k<=10:
            # Simulate the response to this packet as originally generated.
            # Read all five coordinates BEFORE correcting or handing off.
            for point in 1.e3*_tcp(right):
                self._nominal = RETENTION*self._nominal+(1.-RETENTION)*point
            self._expected = (a,u+1)
        profile = prev[None,:]+RAMP*(self._correction-prev)[None,:]
        right[:,:3] += profile*.001
        diag = dict(active=allowed, updated=bool(np.any(self._correction!=prev)),
                    applied=bool(np.any(profile)),reason=reason,
                    correction_mm=self._correction.tolist(),profile_mm=profile.tolist(),
                    residual_mm=(tip-ref).tolist(),tip_mm=tip.tolist(),nominal_mm=ref.tolist())
        return out,diag
