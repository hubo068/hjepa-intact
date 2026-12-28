"""Real ManipArena color blocks. Single-frame detections, no temporal imputation.

Inputs are uncropped RGB uint8. Output confidence is a heuristic matching score
in [0, 1], not a calibrated probability, contact estimate, or completion label.
"""

import math

import cv2
import numpy as np


COLORS = ("red", "yellow", "green")
BLOCK, PAPER = 0, 1
_KERNEL = np.ones((3, 3), np.uint8)


def _hsv(rgb, width):
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[-1] != 3
            or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 8):
        raise ValueError("expected an RGB uint8 image")
    h, w = rgb.shape[:2]
    if w > width:
        rgb = cv2.resize(rgb, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def _masks(hsv, strong=False, wrist_view=False):
    # OpenCV hue is in [0,179]. Training images show the green block is
    # lime while the much larger sheet tends towards turquoise. Red and
    # yellow cubes typically have higher saturation than matching paper.
    sr, sy = (171, 205) if strong else (88, 100)
    r = cv2.inRange(hsv, (0, sr, 35), (10, 255, 255))
    r |= cv2.inRange(hsv, (169, sr, 35), (179, 255, 255))
    y = cv2.inRange(hsv, (16, sy, 56), (31, 255, 255))
    if strong or wrist_view:
        g = cv2.inRange(hsv, (32, 67, 44), (54, 255, 255))
    else:
        g = cv2.inRange(hsv, (55, 62, 51), (93, 255, 255))
    return r, y, g


def _components(mask):
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    for contour in contours:
        x, y, dx, dy = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area < 9 or min(dx,dy) <= 1:
            continue
        yield ((x + dx * .5) / w, (y + dy * .5) / h, dx / w, dy / h,
               area / (w * h), dx / dy, min(1., area / ((dx - 1) * (dy - 1))))


def _fit(value, center, spread):
    return math.exp(-.5 * (math.log(value / center) / spread)**2)


def detect(rgb):
    """Return float32[color, kind, (x,y,score)] with normalized image coordinates.

    Colors follow COLORS, kinds are BLOCK=0 and PAPER=1. Missing triples are zero.
    Thresholds and the table envelope are for the real face camera only.
    """
    hsv = _hsv(rgb, 512)
    out = np.zeros((3, 2, 3), np.float32)
    loose = _masks(hsv)
    strict = _masks(hsv, strong=True)
    for i in range(3):
        for strong, mask in ((False, loose[i]), (True, strict[i])):
            for x,y,w,h,area,ratio,fill in _components(mask):
                if not (.065 < x < .935 and .16 < y < .97):
                    continue
                if (not strong and .006 < area < .075 and .093 < w < .34
                        and .055 < h < .31 and .85 < ratio < 5 and fill > .43):
                    score = .4*_fit(area,.026,.92)+.28*_fit(ratio,2.35,.6)+.32*fill
                    if score > out[i,PAPER,2]:
                        out[i,PAPER] = x,y,score
                if not strong and i == 2:
                    continue
                if not (.00021 < area < .0047 and .01 < w < .078 and
                        .016 < h < .135 and .45 < ratio < 2.15 and fill > .40):
                    continue
                # Suppress isolated fragments of paper. The strong mask
                # separates saturated blocks from the underlying sheets.
                score = (.38*_fit(area,.00145,1.)+.30*_fit(ratio,1.,.52)+.32*fill)
                if not strong:
                    score *= .76
                if score > out[i,BLOCK,2]:
                    out[i,BLOCK] = x,y,score
    return out


def wrist(rgb):
    """Per-color evidence near the gripper jaws in one real wrist image.

    Color near the jaws can also be an ungrasped cube on the table. Combine
    with gripper and vertical motion before interpreting as a lift.
    """
    hsv = _hsv(rgb, 256)
    out = np.zeros(3, np.float32)
    for i, mask in enumerate(_masks(hsv, wrist_view=True)):
        for x,y,w,h,area,ratio,fill in _components(mask):
            if not (.32 < x < .68 and .38 < y < .91 and .00085 < area < .034
                    and .025 < w < .20 and .037 < h < .27 and .39 < ratio < 2.45
                    and fill > .38):
                continue
            location = math.exp(-.5*(((x-.5)/.086)**2+((y-.683)/.165)**2))
            score = location*(.39*_fit(area,.008,1.3)+.28*_fit(ratio,1.,.60)+.33*fill)
            out[i] = max(out[i],score)
    return out


def draw(rgb, detections):
    """Overlay the estimated centers and scores. Invisible objects have no marker."""
    a = rgb.copy()
    h, w = a.shape[:2]
    scale = max(.4, w/1800)
    for color, (name, ink) in enumerate(zip(COLORS, ((255,90,90),(255,222,45),(95,255,145)))):
        for kind, label in enumerate(("block","paper")):
            x,y,score = detections[color,kind]
            if score <= 0:
                continue
            pt = round(float(x)*w), round(float(y)*h)
            message = f"{name[0].upper()} {label} {score:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw,th),_ = cv2.getTextSize(message,font,scale,1)
            top = pt[1]+(2*th if kind==BLOCK else -th)
            origin = max(2,min(w-tw-2,pt[0]-tw//2)),max(th+1,min(h-4,top))
            for paint,t in (((12,16,22),4),(ink,1)):
                cv2.circle(a,pt,max(4,int(w*.012)),paint,t,cv2.LINE_AA)
                cv2.putText(a,message,origin,font,scale,paint,t,cv2.LINE_AA)
    return a
