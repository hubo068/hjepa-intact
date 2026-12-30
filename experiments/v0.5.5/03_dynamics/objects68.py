"""Offline supervision only. Never make these arrays policy inputs.

Public step numbers are one-based. Each decision follows measured step
20 + 5*i. Index t-1 is the state *after* step t. All outputs are in metres
or binary float32. Ground-truth block poses and measured wrists must share
the environment-local world frame. No commands or future skill IDs are read.
"""
import numpy as np

from score51 import COLORS, SETTLE, _tcp
from score65 import _proof


HORIZONS = (5, 20)
STEPS, SPAN = 590, 54
DECISIONS = np.arange(SETTLE, STEPS, 5)


def _center(pose):
    """Rotate the local +20 mm centre offset, matching measure57.xyz (xyzw)."""
    quat = pose[:, 3:7]
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    if (norm < 1.e-8).any():
        raise ValueError("missing block orientation")
    x, y, z, w = (quat / norm).T
    up = np.column_stack((2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)))
    return pose[:, :3] + .020*up


def _grips(rel, z, jaw):
    """Causal lift and loss evidence. Relative positions and elevation in mm.

    A proof requires five consecutive elevated, closed samples at <25 mm,
    with <=8 mm drift from the first. Once certified, retain the hold while
    closed, elevated >=20 mm and within 40 mm. A dip or even a brief break
    cancels this hold and a new proof is needed. It does not prove a loss.

    Loss belongs to the original closed grasp, on the third consecutive
    separated step (>=40 mm). Jaw opening disarms detection immediately.
    There can be only one loss per grasp until a new proof. Confirmation is
    never backdated. owner[t] associates a still-held sample with its grasp.
    """
    gap = np.linalg.norm(rel, axis=1)
    closed = jaw < 3.2
    near = closed & (gap < 40.) & (z >= 20.)
    near[:SETTLE] = False
    proof = _proof(rel, near & (gap < 25.))
    owner = np.zeros(len(z), dtype=np.int32)
    # Sentinel 0 is no grasp. Unlost grasps end beyond the recorded episode.
    loss = [len(z)]
    active = apart = 0
    for t in range(SETTLE, len(z)):
        if not closed[t]:
            active = apart = 0
            continue
        if proof[t] and not active:
            active = len(loss)
            loss.append(len(z))
        if not active:
            continue
        if proof[t] or (owner[t-1] == active and near[t]):
            owner[t] = active
        apart = apart + 1 if gap[t] >= 40. else 0
        if apart == 3:
            loss[active] = t
            active = apart = 0
    return owner, np.asarray(loss)


def _trajectories(arm, objects, names):
    arm, objects = np.asarray(arm, float), np.asarray(objects, float)
    names = list(names)
    if (arm.shape != (STEPS, 14) or objects.ndim != 3
            or objects.shape[:2] != (STEPS, len(names)) or objects.shape[2] < 10
            or len(set(names)) != len(names) or not np.isfinite(arm).all()
            or not np.isfinite(objects).all()):
        raise ValueError("malformed trajectory or missing physical measurements")
    for c, color in enumerate(COLORS):
        a = int(c != 1)  # yellow left, red and green right
        hand = arm[:, a*7:a*7+7]
        block = _center(objects[:, names.index(color+"_brick")])
        rel = block - _tcp(hand)
        z = (block[:, 2] - block[SETTLE-1, 2])*1000.
        owner, loss = _grips(rel*1000., z, hand[:, 6])
        yield c, a, np.column_stack((block, rel)), owner, loss


def events(arm, objects, names):
    """All unique confirmed closed losses by colour, including off-grid events.

    A short grip can be proven and lost between two packet decisions. This
    physical event count must not be inferred by summing overlapping labels.
    """
    return {COLORS[c]: (loss[loss < STEPS]+1).tolist()
            for c, _, _, _, loss in _trajectories(arm, objects, names)}


def labels(arm, objects, names, ids):
    """Targets keyed by the current instruction, independent of later dispatches.

    Shapes are [114, 2 arms, 2 horizons], plus six trailing components on
    future (block XYZ, block minus corresponding TCP XYZ). Inactive targets
    and incomplete horizons are zeroed. valid masks positions and hold.
    risk masks lost, conditioning on a proven grip at the decision step.
    lost asks whether *that grip* will separate closed within (t, t+h].
    A normal opening ends it with no loss. A new grasp can give hold=1 even
    when the initial one was lost. A release never changes the risk mask.
    """
    ids = np.asarray(ids)
    if (ids.shape != (len(DECISIONS), 2) or not np.isfinite(ids).all()
            or not np.equal(ids, np.floor(ids)).all() or ids.min() < 0 or ids.max() > 3*SPAN):
        raise ValueError("expected original dispatch tokens in [0,162]")
    tokens = ids.astype(np.int64)
    target = (tokens-1)//SPAN
    if np.any((tokens != 0) & ((target != 1) != np.arange(2))):
        raise ValueError("target colour does not match the designated arm")
    shape = (*ids.shape, len(HORIZONS))
    out = {k:np.zeros(shape, np.float32) for k in ("valid", "hold", "lost", "risk")}
    out["future"] = np.zeros((*shape, 6), np.float32)
    for c, a, pose, owner, loss in _trajectories(arm, objects, names):
        for j, h in enumerate(HORIZONS):
            idx = np.flatnonzero((target[:, a] == c) & (DECISIONS+h <= STEPS))
            t = DECISIONS[idx]-1
            grip = owner[t]
            out["valid"][idx, a, j] = 1
            out["future"][idx, a, j] = pose[t+h]
            out["hold"][idx, a, j] = owner[t+h] != 0
            out["risk"][idx, a, j] = grip != 0
            out["lost"][idx, a, j] = (loss[grip] > t) & (loss[grip] <= t+h)
    return out


def _binary(truth, prob, mask):
    y = truth[mask].astype(bool)
    p = prob[mask]
    pred = p >= .5
    tp = int((pred & y).sum())
    return dict(n=len(y), positives=int(y.sum()), tp=tp,
                fp=int((pred & ~y).sum()), fn=int((~pred & y).sum()),
                tn=int((~pred & ~y).sum()),
                brier=float(np.square(p-y).mean()) if len(y) else None,
                precision=tp/int(pred.sum()) if pred.any() else None,
                recall=tp/int(y.sum()) if y.any() else None)


def evaluate(truth, future, hold, lost):
    """Micro-averages over valid arm-windows, split by horizon.

    Input predictions use metres and probabilities (not logits). Arbitrary
    batch axes may precede [arm, horizon]. Binary threshold 0.5. A metric
    without a denominator returns None. No independence of windows assumed.
    """
    y = {k:np.asarray(truth[k]) for k in ("valid", "hold", "lost", "risk", "future")}
    p = {"future":np.asarray(future, float), "hold":np.asarray(hold, float),
         "lost":np.asarray(lost, float)}
    shape = y["valid"].shape
    if shape[-2:] != (2, len(HORIZONS)):
        raise ValueError("expected arm and horizon axes")
    for data in (y,p):
        for k,v in data.items():
            expected = (*shape, 6) if k == "future" else shape
            if v.shape != expected or not np.isfinite(v).all():
                raise ValueError("invalid shape or nonfinite "+k)
            if k != "future" and (np.any((v < 0) | (v > 1)) or
                                  (data is y and not np.isin(v, (0,1)).all())):
                raise ValueError("invalid probability or label "+k)
    if (np.any(y["risk"] > y["valid"]) or np.any(y["lost"] > y["risk"])
            or np.any(y["hold"] > y["valid"])):
        raise ValueError("inconsistent masks")
    out = {}
    for j,h in enumerate(HORIZONS):
        valid = y["valid"][..., j].astype(bool)
        risk = y["risk"][..., j].astype(bool)
        err = (p["future"][..., j, :] - y["future"][..., j, :])[valid]
        def mm(x):
            return float(1000*np.linalg.norm(x,axis=-1).mean()) if len(x) else None
        out[str(h)] = dict(count=len(err), xyz_mm=mm(err[:, :3]), relative_mm=mm(err[:, 3:]),
                           hold=_binary(y["hold"][..., j],p["hold"][..., j],valid),
                           lost=_binary(y["lost"][..., j],p["lost"][..., j],risk))
    return out
