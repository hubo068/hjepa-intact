"""Checks for the supplemental, descriptive comparisons."""
from unittest import TestCase
import unittest
from review70 import contrast, pooled


class Review(TestCase):
    def test_copy_keeps_original_target_through_dispatch_change(self):
        from persistence70 import errors
        import numpy as np
        names=["red_brick","green_brick","yellow_brick"]
        arm=np.zeros((590,14))
        obj=np.zeros((590,3,13))
        obj[:,:,6]=1
        obj[:,1,0]=1
        obj[20:,0,0]=.04
        ids=np.zeros((114,2),int)
        ids[0,1]=1
        ids[1,1]=109
        e=errors(arm,obj,names,ids)
        for h in ("5","20"):
            np.testing.assert_allclose(e[h][:,0],[40,0],atol=.001)

    def test_round_from_counts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from review70 import render
        from stats68 import GROUPS,TRAINING
        a=[dict(group=g,seed=i,training=t,bridge=i*4+j<102,native=True,passed=True,event=True)
           for i in range(40) for g in GROUPS for j,t in enumerate(TRAINING)]
        with TemporaryDirectory() as d:
            render(a,Path(d))
            svg=(Path(d)/"V055_dynamics_layouts.svg").read_text(encoding="utf8")
            self.assertEqual(svg.count(">63.8%</text>"),6)

    def test_same_anchors_required(self):
        baseline=[dict(seed=i,bridge=i%2==0,passed=True,event=False,native=True) for i in range(40)]
        altered=[dict(r,bridge=True) for r in reversed(baseline)]
        self.assertEqual(contrast(altered,baseline)["bridge"],dict(won=20,lost=0,n=40,left=40,right=20))
        with self.assertRaises(AssertionError):
            contrast(altered[:-1]+altered[:1],baseline)
        with self.assertRaises(AssertionError):
            contrast(altered[:-1]+[dict(altered[-1],seed=90)],baseline)

    def test_weighted_by_eligible_windows(self):
        a={}
        for i in (1,2,3,4):
            h=dict(n=i,positives=1,tp=1,fp=0,fn=0,tn=i-1,brier=i/10)
            loss=dict(n=0,positives=0,tp=0,fp=0,fn=0,tn=0,brier=None)
            m=dict(count=i,xyz_mm=i,relative_mm=i*10,hold=h,lost=loss)
            a[f"Fwd_{i}"]=dict(events=0,forecasts={k:{"5":m,"20":m}
                             for k in ("normal","swapped","constants")})
        p=pooled(a,"Fwd")["5"]["normal"]
        self.assertEqual(p["xyz_mm"],3)
        self.assertEqual(p["hold"]["tp"],4)
        self.assertAlmostEqual(p["hold"]["brier"],.3)
        self.assertIsNone(p["lost"]["brier"])


if __name__=="__main__":
    unittest.main()
