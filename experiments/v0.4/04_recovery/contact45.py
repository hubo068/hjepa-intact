"""Contact heuristics for the simulated H gripper at five-step query intervals.

Only call during closed-jaw testing or transport, never during opening. The
controller must reset history on each attempt and after changing the jaw
setpoint. No scene poses, contact sensors or intervention labels are used.
"""
import numpy as np


def weak_visible(command, gap, vis, c):
    """Visible object, lower-than-normal squeeze. Re-establish the nominal grip in place."""
    return command > 1.95 and gap < .00060 and float(vis[c]) > .70


def strong_contact(gap, rule):
    """Post-hoc regression variant only. Reassess after each packet."""
    return bool(np.isfinite(gap) and gap >= .00060 and rule == 'loaded')


def pulse(wrist, gap):
    """Advisory only, including wrist history during lift up to current observation."""
    z = np.asarray(wrist[-4:], dtype=float)
    if len(z) < 3 or not np.isfinite(z).all() or not gap < .00045:
        return False
    d = np.diff(z)
    return bool(np.any(((d[:-1] > .25) & (d[1:] < -.45)) |
                       ((d[:-1] < -.65) & (d[1:] > .20))))


def tip_risk(prior, c):
    """Transient colour surge and collapse during load loss, not an absolute orientation."""
    if len(prior) < 3:
        return False
    levels = np.array([v[c] for _,v in prior[-4:]])
    return bool(prior[-1][0] < .00045 and np.any(
        (np.diff(levels)[:-1] > .25) & (np.diff(levels)[1:] < -.45)))


def verdict(phase, gap, vis, c, prior):
    """Evaluate one observation AFTER the preceding command packet.

    gap = measured raw jaw - the actual previous command. vis = current
    active wrist fractions [red, yellow, green]. prior is chronological and
    excludes this sample. 'loaded' means continue under observation.
    'lost_contact' requests stop, retreat, fresh localization and retry.
    """
    if phase not in ("grasp", "carry") or c not in (0, 1, 2):
        raise ValueError("invalid phase or color")
    vis = np.asarray(vis, dtype=float)
    if (vis.shape != (3,) or not np.isfinite(gap) or not np.isfinite(vis).all()
            or (vis < 0).any() or (vis > 1).any()):
        return "uncertain"
    other = int(vis.argmax())
    mismatch = other != c and vis[other] > .70 and vis[c] < .08
    low = gap < .00042
    if phase == "grasp":
        if low and vis[c] < .15 and vis.max() < .4:
            return "empty"
        if mismatch and not low:
            return "wrong_color"
        # A weak pinch can support a visible brick with almost no jaw error.
        if gap < .00060 and vis[c] < .50:
            return "uncertain"
        return "loaded"
    if not len(prior):
        return "uncertain"
    last_gap, last_vis = prior[-1]
    peak = max(float(g) for g, _ in prior)
    # A previously firm grasp can fail while the wrist still sees the
    # dropped brick below. A large drop and fading color support early exit.
    if low and peak >= .00060:
        if last_gap < .00042 or (gap < .30 * peak and vis[c] < .50):
            return "lost_contact"
    # For weak initial grasps require a change in visibility as corroboration.
    # A low gap alone can persist even when the brick moves with the fingers.
    if low and last_gap < .00042 and peak < .00060:
        if max(v[c] for _, v in prior) >= .50 and max(last_vis[c], vis[c]) < .35:
            return "lost_contact"
    if (mismatch and not low and last_vis[other] > .70 and last_vis[c] < .08):
        return "wrong_color"
    return "loaded"


def tip_status(det_history, c):
    """Check reacquisition after retreat, using only front image detections.

    Supply chronological scene_isaac04 detections (3,2,3), ideally three
    clear views before the attempt and three after retreat. 'moved' signals
    a stable new location. Neither motion nor a stationary center proves
    the brick tipped. No orientation can be recovered from center/score.
    """
    if len(det_history) < 3:
        return "unknown"

    def center(window):
        block = np.asarray(window, dtype=float)[:, c, 0, :]
        if not np.isfinite(block).all() or np.min(block[:, 2]) < .45:
            return "unknown", None
        pixels = block[:, :2] * [1280, 720]
        med = np.median(pixels, axis=0)
        if np.max(np.linalg.norm(pixels - med, axis=1)) > 9:
            return "unstable", None
        return "stable", med

    status, now = center(det_history[-3:])
    if now is not None and len(det_history) >= 6:
        _, before = center(det_history[:3])
        if before is not None and np.linalg.norm(now - before) > 18:
            return "moved"
    return status
