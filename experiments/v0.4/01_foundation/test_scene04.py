"""Geometric unit tests and optional visual anchors from three training records."""

from pathlib import Path
import unittest

import cv2
import numpy as np

from scene04 import BLOCK, PAPER, detect, draw, wrist


class SceneTests(unittest.TestCase):
    def test_empty_and_invalid(self):
        rgb = np.full((288,512,3),205,np.uint8)
        np.testing.assert_array_equal(detect(rgb),np.zeros((3,2,3)))
        np.testing.assert_array_equal(wrist(rgb),np.zeros(3))
        for bad in (rgb[...,0],rgb.astype(float)):
            with self.assertRaises(ValueError):
                detect(bad)

    def test_rearrangement_and_same_color_placement(self):
        papers = [(163,75,86),(204,177,55),(52,120,79)]
        cubes = [(144,39,32),(147,119,4),(119,133,60)]
        for indices in ((0,1,2),(1,2,0),(2,0,1)):
            for placed in (True,False):
                a = np.full((288,512,3),205,np.uint8)
                expected = np.zeros((3,2,2))
                for j,i in enumerate(indices):
                    x = 141+115*j
                    a[98:142,x-48:x+48] = papers[i]
                    expected[i,PAPER] = x,120
                    xx,yy = (x-12,120) if placed else (435-x//2,221)
                    a[yy-7:yy+7,xx-7:xx+7] = cubes[i]
                    expected[i,BLOCK] = xx,yy
                result = detect(a)
                np.testing.assert_allclose(result[:,:,:2]*[512,288],expected,atol=1)
                self.assertTrue(np.all((result[:,:,2]>.7)&(result[:,:,2]<=1)))
                original = a.copy()
                self.assertFalse(np.array_equal(draw(a,result),original))
                np.testing.assert_array_equal(a,original)

    def test_paper_only_and_wrist(self):
        a = np.full((192,256,3),220,np.uint8)
        a[65:98,92:155] = 163,75,86
        self.assertGreater(detect(a)[0,PAPER,2],.6)
        self.assertEqual(detect(a)[0,BLOCK,2],0.)
        self.assertFalse(wrist(a).any())
        a[121:142,118:138] = 75,14,8
        self.assertGreater(wrist(a)[0],.65)
        self.assertFalse(wrist(a)[1:].any())

    def test_review_anchors(self):
        # Raw training frames are not distributed with the code. Review sheets
        # have a 384x216 letterboxed front panel. Do not use validation or test here.
        base = Path(__file__).resolve().parent
        if base.name=="01_foundation": base=base.parents[2]
        roots = (base/"results/artifacts/v01",base.parent/"artifacts/v01")
        root = next((p for p in roots if (p/"review_002.jpg").is_file()),None)
        if root is None:
            self.skipTest("no training contact sheets")
        for ep,centers in [(0,[(190,135),(304,168),(286,167)]),
                           (2,[(201,181),(79,183),(93,136)]),
                           (8,[(77,179),(95,136),(174,180)])]:
            bgr = cv2.imread(str(root/f"review_{ep:03d}.jpg"))
            front = cv2.cvtColor(bgr[146:362,:384],cv2.COLOR_BGR2RGB)
            result = detect(front)
            np.testing.assert_allclose(result[:,BLOCK,:2]*[384,216],centers,atol=6)
            self.assertTrue(np.all(result[:,PAPER,2]>.5))
            self.assertTrue(np.all(result[:,BLOCK,2]>.4))


if __name__ == "__main__":
    unittest.main()
