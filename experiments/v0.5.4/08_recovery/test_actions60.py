import unittest
import numpy as np

from actions60 import Move60, side, features
from moves43 import pose
from retryplus59 import windows
from schedule60 import schedule
from study60 import METHODS


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        self.start=pose([.05,-.25],-.16,1.88,65,0)
        self.home=pose([0.,-.5],-.09,4.5,65,0)
        self.goal=np.array([.21,-.27])

    def move(self,c,u,a):
        return Move60(a,c,4+28*c+u,self.start,self.home,self.goal,self.start,"empty")

    def test_clock(self):
        for c in range(3):
            for u in range(23,33):
                q=4+28*c+u
                for a in range(3):
                    m=self.move(c,u,a)
                    self.assertLessEqual(q+m.cost//5,60 if c==0 else 118)
                    self.assertEqual(m.cost,[130-5*(u-23),120,20+sum(windows(u))][a])
                    if a!=2:
                        for t in range(m.cost//5+1):
                            y,note,meta=m.step(q+t,[],self.start)
                            self.assertEqual(y.shape,(5,7))
                            self.assertIsNone(note)
                        np.testing.assert_allclose(y[-1],self.home)
                    else:
                        for t in range(4):
                            _,note,meta=m.step(q+t,[],self.start)
                            self.assertIsNone(note["target"])
                            self.assertEqual(meta["step"],t)

    def test_continue_is_suffix(self):
        for c in range(3):
            nominal=self.move(c,23,0)
            for u in range(24,33):
                np.testing.assert_array_equal(nominal.seq[u-23:],self.move(c,u,0).seq)

    def test_features(self):
        state=np.r_[self.start,self.home]
        e=dict(jaw=1.9,height_mm=63.,pad=.5,edge=.5,gap_mm=None,
               nearest_mm=55.,offset_y_mm=25.,front_score=0.,wrist_valid=True)
        for c in range(3):
            checks=[dict(label="empty",evidence=e) for _ in range(24)]
            obs=features(c,23,checks,state,self.goal)
            self.assertEqual(len(obs),32)
            self.assertEqual(obs[c],1.)
            self.assertEqual(obs[5],1.)
            self.assertTrue(all(np.isfinite(obs)))
            with self.assertRaises(AssertionError):
                features(c,23,checks+[checks[0]],state,self.goal)
        self.assertEqual(side(0),side(2))
        self.assertNotEqual(side(1),side(2))

    def test_complete(self):
        jobs=schedule()
        self.assertEqual(len(jobs),24)
        self.assertEqual(len({(g,k) for g,k,_,_ in jobs}),24)
        self.assertEqual({(b,m) for _,_,b,m in jobs},{(b,m) for b in range(4) for m in METHODS})


if __name__=="__main__":
    unittest.main()
