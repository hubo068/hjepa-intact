"""Independent front-camera check for a released block on its matching paper.

Call with post-release detections only, never the table hand-off waypoint.
This is a planar visual relation. It cannot certify vertical contact, grip
release or official task success. No executed-action or simulator state enters.
"""
import numpy as np

from sort04 import BLOCK, PAPER, backproject


_FRAMES = 3
_IMAGE = np.array([1280., 720.])
_HALF = np.array([.080, .120])
_MARGIN = .012


def verify(history, color, dest):
    """Check the newest three consecutive front detections for one color.

    dest is the planned XY release point in metres. The paper can be offset
    from this point by the existing control44.target convention. Its location
    must still be supported by the current image. Never use a stopped motion
    or an old detection as evidence that the block arrived.
    """
    if isinstance(color, (bool, np.bool_)) or not isinstance(color, (int, np.integer)) or color not in range(3):
        raise ValueError('color must index red, yellow or green')
    goal = np.asarray(dest, dtype=float)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError('dest must be a finite XY pair in metres')
    result = dict(status='unknown', reason='short_history', frames=min(len(history), _FRAMES),
                  block_xy=None, paper_xy=None, delta_mm=None)
    if len(history) < _FRAMES:
        return result
    raw = np.asarray(history[-_FRAMES:], dtype=float)
    if raw.shape != (_FRAMES, 3, 2, 3):
        raise ValueError('expected a history of [color,kind,(u,v,score)] detections')
    views = raw[:, color]
    for kind, name in ((BLOCK, 'block'), (PAPER, 'paper')):
        obs = views[:, kind]
        uv = obs[:, :2]
        if (not np.isfinite(obs).all() or np.any(obs[:, 2] < .45)
                or np.any((uv <= 0.) | (uv >= 1.))):
            return dict(result, reason=name + '_not_visible')
        result[name + '_min_score'] = float(obs[:, 2].min())
        # Require pairwise agreement. A moving object traversing a paper edge
        # may have a plausible median for one query.
        span = np.linalg.norm((uv[:, None] - uv[None, :]) * _IMAGE, axis=-1).max()
        result[name + '_span_px'] = float(span)
        if span > 9.:
            return dict(result, reason=name + '_unstable')

    block = np.stack([backproject(x, -.220) for x in views[:, BLOCK, :2]])
    paper = np.stack([backproject(x, -.233) for x in views[:, PAPER, :2]])
    result.update(block_xy=np.median(block, axis=0).tolist(),
                  paper_xy=np.median(paper, axis=0).tolist(),
                  delta_mm=(1000 * np.median(block - paper, axis=0)).tolist())
    # Support a direct center target and the offset used to keep the gripper
    # away from the far edge. A different sheet or a shifted, partly covered
    # paper is not trustworthy enough to trigger a corrective pick.
    offsets = [[0., 0.], [.033, 0.]]
    if color == 2:
        offsets += [[.033, -.052], [.033, .052]]
    residual = abs(paper[:, None] - (goal + np.asarray(offsets)))
    error = float(residual.max(axis=(0, 2)).min())
    result['paper_anchor_error_mm'] = 1000 * error
    if error > .030:
        return dict(result, reason='paper_target_conflict')

    # Keep an uncertainty band around the XY thresholds. For rejection the
    # block must stay outside the SAME edge in all three views.
    delta = block - paper
    if np.all(abs(delta) < _HALF - _MARGIN):
        return dict(result, status='confirmed', reason='stable_inside')
    if np.any((delta > _HALF + _MARGIN).all(axis=0) |
              (delta < -_HALF - _MARGIN).all(axis=0)):
        return dict(result, status='rejected', reason='stable_outside')
    return dict(result, reason='near_boundary')
