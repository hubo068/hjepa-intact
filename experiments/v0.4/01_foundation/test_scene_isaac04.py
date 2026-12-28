"""Unit tests and offline replay of front-camera JPEGs from Isaac.

python -m unittest test_scene_isaac04
python src/test_scene_isaac04.py --runs runs/isaac04_* --output report.json
"""
import argparse
import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

import scene04
from scene_isaac04 import BLOCK, PAPER, COLORS, detect


class IsaacSceneTests(unittest.TestCase):
    def test_blank_and_invalid(self):
        rgb = np.full((360, 640, 3), 230, np.uint8)
        d = detect(rgb)
        self.assertEqual(d.dtype, np.float32)
        np.testing.assert_array_equal(d, np.zeros((3, 2, 3)))
        for bad in (rgb[..., 0], rgb.astype(float)):
            with self.assertRaises(ValueError):
                detect(bad)

    def test_green_paper_without_green_wall_or_block_confusion(self):
        hsv = np.full((360, 640, 3), (0, 0, 230), np.uint8)
        hsv[85:145, 50:190] = 69, 255, 104  # dark, saturated green
        hsv[175:207, 420:449] = 48, 160, 145
        for color in ((63, 47, 229), (75, 62, 244), (64, 35, 210)):
            hsv[110:170, 250:390] = color
            d = detect(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
            self.assertTrue(np.all(d[2, :, 2] > .8))
            np.testing.assert_allclose(d[2, :, :2] * [640, 360],
                                       [[434, 191], [320, 140]], atol=1.)
            np.testing.assert_array_equal(d[:2], 0.)
        hsv[110:170, 250:390] = 0, 0, 230
        d = detect(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
        np.testing.assert_array_equal(d[2, PAPER], 0.)

    def test_rearrangement_and_placement(self):
        colors = [(3, 128, 224), (29, 114, 234), (63, 47, 229)]
        blocks = [(1, 143, 149), (30, 135, 196), (48, 160, 145)]
        for placed in (True, False):
            for order in ((1, 2, 0), (0, 1, 2), (2, 0, 1)):
                hsv = np.full((360, 640, 3), (0, 0, 230), np.uint8)
                expected = np.zeros((3, 2, 2))
                for j, i in enumerate(order):
                    x, y = 160 + 155*j, 138
                    hsv[y-30:y+30, x-68:x+68] = colors[i]
                    expected[i, PAPER] = x, y
                    xx, yy = (x, y) if placed else (475 - j*115, 196)
                    hsv[yy-16:yy+16, xx-14:xx+14] = blocks[i]
                    expected[i, BLOCK] = xx, yy
                d = detect(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
                np.testing.assert_allclose(d[:, :, :2] * [640, 360], expected, atol=1.)
                self.assertTrue(np.all((d[:, :, 2] > .8) & (d[:, :, 2] <= 1.)))

    def test_split_green_paper(self):
        hsv = np.full((360, 640, 3), (0, 0, 230), np.uint8)
        hsv[98:158, 200:340] = 63, 47, 229
        hsv[90:170, 251:278] = 45, 20, 40
        d = detect(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
        self.assertGreater(d[2, PAPER, 2], .45)
        np.testing.assert_allclose(d[2, PAPER, :2] * [640, 360], [270, 128], atol=1.)
        np.testing.assert_array_equal(d[2, BLOCK], 0.)


def evaluate(folder, threshold=.45):
    images = sorted(folder.glob("frame_*_0.jpg"), key=lambda f: int(f.stem.split("_")[1]))
    if not images:
        raise ValueError(f"no front camera samples in {folder}")
    old, new, ids, green_hsv = [], [], [], []
    for path in images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"cannot decode {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if ids and (w, h) != size:
            raise ValueError("front camera resolution changed")
        size = (w, h)
        ids.append(int(path.stem.split("_")[1]))
        old.append(scene04.detect(rgb))
        d = detect(rgb)
        new.append(d)
        if d[2, PAPER, 2] >= threshold:
            x, y = np.rint(d[2, PAPER, :2] * size).astype(int)
            patch = rgb[max(0,y-5):y+6, max(0,x-5):x+6]
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            green_hsv.append((ids[-1], np.median(hsv, axis=(0, 1))))

    def counts(arr):
        mask = arr[:, :, :, 2] >= threshold
        return dict(complete_views=int(np.sum(mask.all(axis=(1, 2)))),
                    by_color={c:dict(block=int(b), paper=int(p))
                              for c, (b, p) in zip(COLORS, mask.sum(axis=0))})

    data = np.asarray(new)
    after_first = np.asarray(ids) > 0
    stability = {}
    for i, color in enumerate(COLORS):
        visible = data[:, i, PAPER, 2] >= threshold
        xy = data[after_first & visible, i, PAPER, :2] * size
        if not len(xy):
            continue
        median = np.median(xy, axis=0)
        drift = np.linalg.norm(xy - median, axis=1)
        stability[color] = dict(n=len(xy), median_xy_px=median.round(2).tolist(),
                                max_drift_px=round(float(drift.max()), 3))
    post = [hsv for i, hsv in green_hsv if i > 0]
    first = next((hsv.tolist() for i, hsv in green_hsv if i == 0), None)
    return dict(run=folder.name, frames=len(ids), ids=ids, size=size, threshold=threshold,
                note="Detection counts and distance to median on saved JPEGs. No correctness labels.",
                previous=counts(np.asarray(old)), current=counts(data),
                paper_stability_excluding_q0=stability,
                green_center_hsv_q0=first,
                green_center_hsv_median_excluding_q0=np.median(post, axis=0).tolist() if post else None)


if __name__ == "__main__":
    if "--runs" not in sys.argv:
        unittest.main()
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps([evaluate(folder) for folder in args.runs], indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
