"""Single-frame detector for the uncropped Isaac sort_blocks front RGB camera.

The interface matches scene04.detect. The simulator's material colors, exposure
and camera are different, so the real camera detector remains unchanged.
"""
import cv2
import numpy as np

from scene04 import BLOCK, PAPER, COLORS, _fit, _hsv, draw


# OpenCV HSV. Each row contains the block band followed by the paper band.
# Hue values >179 wrap into the red end of the spectrum.
_BANDS = (
    ((164, 188, 56, 255, 68, 194), (167, 188, 56, 180, 181, 255)),
    ((19, 34, 62, 226, 77, 226), (20, 35, 65, 250, 190, 255)),
    ((37, 55, 67, 230, 80, 216), (55, 92, 28, 120, 170, 255)),
)
_OPEN = np.ones((3, 3), np.uint8)
_CLOSE = np.ones((5, 5), np.uint8)


def _contours(hsv, band):
    h0, h1, s0, s1, v0, v1 = band
    mask = cv2.inRange(hsv, (h0, s0, v0), (min(h1, 179), s1, v1))
    if h1 > 179:
        mask |= cv2.inRange(hsv, (0, s0, v0), (h1 - 180, s1, v1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE)
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def _paper_center(contour, fallback):
    # A table rectangle projects to a trapezoid. Diagonals still intersect
    # at the projected center, even when the bounding box is asymmetric.
    hull = cv2.convexHull(contour)
    quad = cv2.approxPolyDP(hull, 0.022 * cv2.arcLength(hull, True), True)
    if len(quad) != 4:
        return fallback
    a, b, c, d = quad.reshape(4, 2).astype(float)
    u, v = c - a, d - b
    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) < 1e-6:
        return fallback
    t = ((b[0] - a[0]) * v[1] - (b[1] - a[1]) * v[0]) / det
    return a + t * u


def _paper_parts(contours, h, w):
    # An arm can divide one sheet into two large pieces. Only group
    # horizontally adjacent pieces with substantial vertical overlap.
    parts = [(c, cv2.boundingRect(c), cv2.contourArea(c)) for c in contours
             if cv2.contourArea(c) > .0015 * w * h]
    for a, (x, y, dx, dy), area in parts:
        if dy < .095 * h or area < .009 * w * h:
            continue
        for b, (u, v, du, dv), other in parts:
            if a is b or other > area or dv < .075 * h:
                continue
            overlap = min(y + dy, v + dv) - max(y, v)
            gap = max(x, u) - min(x + dx, u + du)
            if overlap > .65 * min(dy, dv) and -.02 * w < gap < .07 * w:
                yield cv2.convexHull(np.concatenate((a, b))), area + other


def _stabilize_sheet_row(papers):
    # In sort_blocks the three sheets are evenly spaced in a row. For
    # one partially occluded detection, cross-check its center with the
    # other two visible sheets. Never invent a detection or raise its score.
    order = np.argsort(papers[:, 0])
    ranked = papers[order]
    weak = np.flatnonzero(ranked[:, 2] < .90)
    if len(weak) != 1 or ranked[weak[0], 2] < .45:
        return
    k = int(weak[0])
    i, j = [p for p in range(3) if p != k]
    step = (ranked[j, :2] - ranked[i, :2]) / (j - i)
    if .18 < step[0] < .24 and abs(step[1]) < .02:
        estimate = ranked[i, :2] + (k - i) * step
        offset = np.abs(estimate - ranked[k, :2])
        if .012 < offset[0] < .06 and offset[1] < .05:
            papers[order[k], :2] = estimate


def detect(rgb):
    """Return float32[color, kind, (x,y,score)] with normalized coordinates.

    Colors are red, yellow, green. Kinds are block, paper. Missing triples
    are zero. Scores measure appearance fit, not probability or task success.
    The caller should wait for stable consecutive views after a reset.
    """
    hsv = _hsv(rgb, 1280)
    h, w = hsv.shape[:2]
    out = np.zeros((3, 2, 3), np.float32)
    for color, bands in enumerate(_BANDS):
        for kind, band in enumerate(bands):
            contours = _contours(hsv, band)
            candidates = [(c, cv2.contourArea(c)) for c in contours]
            if kind == PAPER:
                candidates.extend(_paper_parts(contours, h, w))
            for contour, area in candidates:
                frac = area / (w * h)
                if frac < .0009:
                    continue
                x, y, dx, dy = cv2.boundingRect(contour)
                center = (x + .5 * (dx - 1), y + .5 * (dy - 1))
                ratio = dx / dy
                fill = area / (dx * dy)
                if kind == PAPER:
                    if not (.012 < frac < .065 and .13 < dx / w < .33
                            and .095 < dy / h < .23 and 1.25 < ratio < 3.6
                            and .16 < center[1] / h < .58 and fill > .35):
                        continue
                    score = .4*_fit(frac, .032, .50) + .3*_fit(ratio, 2.35, .42) + .3*fill
                    center = _paper_center(contour, center)
                else:
                    if not (frac < .010 and .021 < dx / w < .112
                            and .045 < dy / h < .155 and .39 < ratio < 1.75
                            and .22 < center[1] / h < .82 and fill > .35):
                        continue
                    score = .4*_fit(frac, .00325, .70) + .3*_fit(ratio, .91, .50) + .3*fill
                if score > out[color, kind, 2]:
                    out[color, kind] = center[0] / w, center[1] / h, score
    _stabilize_sheet_row(out[:, PAPER])
    return out
