"""Sparse waypoint and recovery suggestions from the frozen V0.4 action policy.

The learned output is five predicted actions. The bounded offsets and the
wait/retry threshold below are explicit simulation rules, not a trained head.
No task label, simulator state, failure type or injection flag enters this worker.
"""
import base64
import contextlib
import json
import sys
from time import perf_counter

import cv2
import numpy as np

from actor43 import _model_input, _world_dims


def soft(value, half):
    """Odd, smooth away from zero, reaches half scale at abs(value) == half."""
    return float(value / (half + abs(value)))


def readout(kind, current, predicted, target):
    """Active arm, world XYZ in metres and raw H gripper in radians."""
    if kind not in ('carry', 'recovery'):
        raise ValueError('Expected carry or recovery')
    x = np.asarray(predicted, float)
    now = np.asarray(current, float)
    goal = np.asarray(target, float)
    if x.shape != (5, 4) or now.shape != (4,) or goal.shape != (3,):
        raise ValueError('Expected 5x4 predictions, measured XYZ/jaw, target XYZ')
    if not all(np.isfinite(v).all() for v in (x, now, goal)):
        raise ValueError('Nonfinite prediction or measured pose')
    # Within-block trend is less sensitive to the real-to-Isaac pose offset.
    trend = x[-2:].mean(axis=0) - x[:2].mean(axis=0)
    shift = x[-1] - now
    z_signal = .65 * soft(trend[2], .006) + .35 * soft(shift[2], .025)
    x_signal = .65 * soft(trend[0], .008) + .35 * soft(shift[0], .030)
    # Opening or lifting favours one extra look. Progress towards the
    # reacquired approach point favours an immediate retry after safety checks.
    direction = goal[:2] - now[:2]
    progress = float(trend[:2] @ direction / max(np.linalg.norm(direction), 1e-6))
    opening = .75 * soft(trend[3], .12) + .25 * soft(shift[3], .65)
    wait_score = .45*opening + .35*z_signal - .20*soft(progress, .008)
    decision = 'wait' if kind == 'recovery' and wait_score > .05 else 'retry'
    return dict(dz=.012*z_signal if kind == 'carry' else 0.,
                retry_dx=.004*x_signal if kind == 'recovery' else 0.,
                decision=decision,
                stats=dict(kind=kind, trend_xyz_jaw=trend.tolist(), shift_xyz_jaw=shift.tolist(),
                           z_signal=z_signal, x_signal=x_signal, opening=opening,
                           progress_m=progress, wait_score=wait_score, wait_threshold=.05,
                           zero_signal=dict(dz=0., retry_dx=0., decision='retry')))


def _vec(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f'Expected a finite {n}-vector')
    return a


def decode(items):
    if len(items) != 3:
        raise ValueError('Expected front, left wrist and right wrist RGB')
    images = []
    for item in items:
        buf = np.frombuffer(base64.b64decode(item, validate=True), np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('Invalid camera image')
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return images


def suggest(live, req):
    import torch
    t = perf_counter()
    arm = req['arm']
    if arm not in (0, 1):
        raise ValueError('Unknown arm')
    state, home = _vec(req['state'], 14), _vec(req['home'], 14)
    start, target = _vec(req['start'], 7), _vec(req['target'], 7)
    images = decode(req['rgb'])
    # Events can be many seconds apart. Treat current measured pose as held for
    # the short history rather than interpolating between unrelated events.
    live.reset()
    rel = _model_input(state, home)
    with torch.inference_mode():
        pose = torch.as_tensor(rel, device=live.am.device, dtype=live.am.dtype)[None]
        live.prev = (pose - live.am) / live.std
        raw = np.asarray(live.step(images, rel), float)
    if raw.shape != (5, 14) or not np.isfinite(raw).all():
        raise ValueError('Expected finite 5x14 frozen actor output')
    idx = [arm*3, arm*3+1, arm*3+2, 6+arm]
    active = _world_dims(raw, home)[:, idx]
    current = state.reshape(2, 7)[arm, [0, 1, 2, 6]]
    result = readout(req['kind'], current, active, target[:3])
    result['stats'].update(
        arm=int(arm), history='measured_pose_held', model='train_20261226_183620/intact',
        goal='fit04_20261226_215243/full', model_input=rel.tolist(),
        actor_raw=raw.tolist(), active_world_xyz_jaw=active.tolist(),
        current_xyz_jaw=current.tolist(), start=start.tolist(), target=target.tolist(),
        inference_ms=(perf_counter()-t)*1000.)
    return result


def process():
    from serve04 import Live04, FIT
    live = Live04(FIT)
    live.model.eval().requires_grad_(False)
    live.goal.eval().requires_grad_(False)
    yield dict(ready=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req.get('reset'):
            live.reset()
            yield dict(ready=True)
        else:
            yield suggest(live, req)


if __name__ == '__main__':
    reply = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for row in process():
            print(json.dumps(row, allow_nan=False), file=reply, flush=True)
