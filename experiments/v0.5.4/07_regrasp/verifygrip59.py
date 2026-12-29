"""Independent first-pass grip observer for Isaac sort_blocks.

Call once at the beginning of every five-control packet. Only measured pose,
jaw, the front RGB and the selected wrist RGB enter the classifier. A fresh
instance is required for each new attempt. Decisions are advisory.
"""
import numpy as np

from scene_isaac04 import detect
from verifier55 import _block


def _color(rgb, color):
    if color != 1:
        return _block(rgb, color)
    # Yellow is paler at the left fingertips than in the overhead camera.
    r, g, b = np.moveaxis(rgb.astype(np.int32), 2, 0)
    return ((r >= 40) & (g >= 40) & (r < 227) & (g < 227)
            & (r * 10 >= g * 7) & (g * 10 >= r * 7)
            & (10 * np.minimum(r, g) > 12 * b + 65))


def _measure(u, a, c, state, ims):
    s = np.asarray(state, dtype=float)
    if s.shape != (14,) or not np.isfinite(s).all() or len(ims) != 3:
        raise ValueError("Expected a finite 14-vector and three RGB views")
    front, wrist = ims[0], ims[a + 1]
    for image in (front, wrist):
        if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
                or min(image.shape[:2]) < 8):
            raise ValueError("Expected uint8 HWC RGB")
    hand = s[a * 7:a * 7 + 7]
    pitch, yaw = hand[4:6]
    tip = hand[:3] + .154 * np.array([np.cos(yaw) * np.cos(pitch),
                                     np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    z = float((tip[2] + .220) * 1000.)
    jaw = float(hand[6])
    # Do not interpret a target approached with open fingers as an earlier grip.
    if u < 14:
        return z, jaw, 0., 150., 150., 0., 0., 0., False

    # The same observed-tip projection and 3 mm samples as verifier55.frame.
    x, y, h = tip - [-.23765, -.25918, .287]
    f = 686.209386 / max(.1, .57357379 * x - .8191539 * h)
    cx, cy = 640 - f * y, 360 - f * (.8191539 * x + .57357379 * h)
    height, width = front.shape[:2]
    offset = f * np.linspace(-.105, .105, 71)
    ix = np.rint((cx + offset) * width / 1280).astype(int)
    iy = np.rint((cy + offset) * height / 720).astype(int)
    rgb = front[iy.clip(0, height - 1)[:, None], ix.clip(0, width - 1)]
    rgb[(iy[:, None] < 0) | (iy[:, None] >= height) | (ix < 0) | (ix >= width)] = 0
    i, j = np.nonzero(_color(rgb, c))
    nearest = float(3 * np.hypot(i - 35, j - 35).min()) if len(i) else 150.
    offset_y = float(3 * (i.mean() - 35)) if len(i) else 0.
    bx, by, score = map(float, detect(front)[c, 0])
    gap = min(150., float(1000 * np.hypot(bx * 1280 - cx, by * 720 - cy) / f)) if score else 150.

    height, width = wrist.shape[:2]
    patch = wrist[(np.arange(60) * height // 60)[:, None], np.arange(80) * width // 80]
    mask = _color(patch, c)
    pad = float(mask[45:, 30:50].mean())
    edge = float(mask[-3:, 25:55].mean())
    usable = bool(np.mean(patch.max(axis=2) > 12) >= .08)
    return z, jaw, score, gap, nearest, offset_y, pad, edge, usable


class Grip59:
    """Two-view confirmation, with a memory of prior elevated retention."""

    def __init__(self, a, c):
        if a not in (0, 1) or c not in (0, 1, 2):
            raise ValueError("Expected arm 0/1 and color 0/1/2")
        self.a, self.c = int(a), int(c)
        self._last = -1
        self._high = self._separate = self._together = 0
        self._peak = None
        self._retained = False

    def step(self, u, state, ims):
        return self._update(u, *_measure(u, self.a, self.c, state, ims))

    def _update(self, u, z, jaw, score, gap, nearest, offset_y, pad, edge, usable):
        if not isinstance(u, (int, np.integer)) or not 0 <= u <= 32 or u != self._last + 1:
            raise ValueError("Each attempt needs consecutive observations starting at u=0")
        self._last = int(u)
        closed = jaw < 3.2
        near = (nearest < 25. and abs(offset_y) < 27.) or (score >= .45 and gap < 29.)
        wrist = pad >= .08 or edge >= .18
        together = bool(u >= 14 and usable and closed and wrist and near
                        and not (score >= .55 and gap > 35.))
        elevated = together and z >= 24.
        # Missing detection has a 150 mm sentinel gap. Always require positive
        # detection before deciding that a target has separated from the hand.
        separate = bool(u >= 15 and usable and score >= .65 and gap >= 55.
                        and pad <= .035 and edge <= .07)
        self._together = self._together + 1 if together else 0
        self._high = self._high + 1 if elevated else 0
        self._separate = self._separate + 1 if separate else 0
        if self._high >= 2:
            self._retained = True
            self._peak = z if self._peak is None else max(z, self._peak)
        fall = 0. if self._peak is None else max(0., self._peak - z)
        label, reason = "unknown", "insufficient_evidence"
        if u < 18:
            reason = "await_lift"
        elif self._separate >= 2:
            label = "slip" if self._retained else "empty"
            reason = "visible_separation"
        elif self._retained and self._together >= 2:
            if z <= 35. and fall >= 18.:
                label, reason = "dip", "low_with_target"
            elif z >= 24.:
                label, reason = "held", "elevated_with_target"
        evidence = dict(height_mm=z, jaw=jaw, front_score=score, gap_mm=gap if score else None,
                        nearest_mm=nearest, offset_y_mm=offset_y, pad=pad, edge=edge,
                        wrist_valid=bool(usable), together=self._together, separated=self._separate,
                        prior_high=self._retained, fall_mm=fall, reason=reason)
        return dict(label=label, recover=label in ("empty", "slip"), evidence=evidence)
