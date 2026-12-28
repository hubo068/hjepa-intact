"""Sparse current-view inference for the V0.4 learned recovery gate."""
import contextlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

from actor43 import _model_input, _world_dims
from worker44 import decode

HEAD = Path(__file__).resolve().parent.parent/'runs/v045_train/head.npz'
SENSORS = ('gap_mrad', 'wrist_max', 'wrist_full', 'wrist_flank', 'wrist_top',
           'front_visible', 'tcp_z', 'carry', 'weak_visible_grasp', 'small_gap_carry')
ACTOR = ('actor_shift_z', 'actor_trend_z', 'actor_speed_xy', 'actor_opening',
         'actor_shift_xy')


def tcp(arm):
    return arm[:3] + Rotation.from_euler('xyz', arm[3:6]).apply([.154, 0., 0.])


def physical(images, state, arm, gap, phase, wrist):
    if phase not in ('grasp', 'carry') or arm not in (0, 1):
        raise ValueError('invalid phase or arm')
    w = np.asarray(wrist, float)
    if w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError('invalid wrist scores')
    # Include all hues. A different-colour load must not be dropped.
    active = images[arm + 1]
    h, b = active.shape[:2]
    hsv = cv2.cvtColor(active, cv2.COLOR_RGB2HSV)
    mask = (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 20)
    flank = mask[int(.8*h):int(.96*h), int(.20*b):int(.80*b)].mean()
    top = mask[int(.62*h):int(.8*h), int(.34*b):int(.65*b)].mean()
    g = np.clip(float(gap)*1000., -.1, 2.5)
    carry = float(phase == 'carry')
    small = np.clip((.7-g)/.5, 0., 1.)
    full = np.clip((w.max()-.8)/.2, 0., 1.)
    return np.array([g, w.max(), full, flank, top, float(images[0].std() > 2),
                     tcp(state.reshape(2, 7)[arm])[2], carry,
                     small*full*(1.-carry), small*carry])


def features(live, images, state, home, arm, gap, phase, wrist):
    """No future, no case id, no intended colour. Same sparse history as worker44."""
    import torch
    state = np.asarray(state, float).reshape(14)
    home = np.asarray(home, float).reshape(14)
    base = physical(images, state, arm, gap, phase, wrist)
    rel = _model_input(state, home)
    live.reset()
    with torch.inference_mode():
        pose = torch.as_tensor(rel, device=live.am.device, dtype=live.am.dtype)[None]
        live.prev = (pose - live.am)/live.std
        raw = live.step(images, rel)
    pred = _world_dims(raw, home)[:, [arm*3, arm*3+1, arm*3+2, arm+6]]
    now = state.reshape(2, 7)[arm, [0, 1, 2, 6]]
    shift = pred[-1] - now
    trend = pred[-2:].mean(axis=0) - pred[:2].mean(axis=0)
    values = np.r_[base, shift[2], trend[2], np.linalg.norm(trend[:2]),
                   trend[3], np.linalg.norm(shift[:2])]
    if not np.isfinite(values).all():
        raise ValueError('non-finite recovery features')
    return values


def actor():
    from serve04 import Live04, FIT
    live = Live04(FIT)
    for model in (live.dino, live.model, live.goal):
        model.eval().requires_grad_(False)
    return live


def logits(head, x):
    z = np.clip((np.asarray(x)-head['mean'])/head['scale'], -4., 4.)
    return z @ head['coef'] + head['bias']


def predict(head, values):
    score = float(logits(head, values))
    threshold = float(head['threshold'])
    p = float(expit(score))
    return dict(recover=p >= threshold, prob=p, threshold=threshold,
                features=values.tolist(), actor_logit=float(
                    (np.clip((values-head['mean'])/head['scale'], -4., 4.)
                     * head['coef'])[len(SENSORS):].sum()))


def process():
    cv2.setNumThreads(1)
    with np.load(HEAD, allow_pickle=False) as data:
        head = dict(data)
    if tuple(head['names']) != SENSORS+ACTOR:
        raise ValueError('feature order changed')
    live = actor()
    yield dict(ready=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req.get('reset'):
            live.reset()
            yield dict(ready=True)
            continue
        x = features(live, decode(req['rgb']), req['state'], req['home'],
                     req['arm'], req['gap'], req['phase'], req['wrist'])
        yield predict(head, x)


if __name__ == '__main__':
    reply = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for answer in process():
            print(json.dumps(answer, allow_nan=False), file=reply, flush=True)
