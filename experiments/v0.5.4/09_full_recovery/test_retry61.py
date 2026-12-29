"""Synthetic observation/controller tests. No log data or simulator required."""
import json
import unittest

import numpy as np

from moves43 import pose
from retry61 import Retry61, locate61, _sl
from retryplus59 import windows
from timing58 import tcp


def image(c, x=.083, y=-.27, score=.82):
    # Forward projection at the nominal block height used by backproject.
    x += .23765
    y += .25918
    z = -.220-.287
    f = 686.209386/(.57357379*x-.8191539*z)
    det = np.zeros((3,2,3))
    det[c,0] = [(640-f*y)/1280.,(360-f*(.8191539*x+.57357379*z))/720.,score]
    return det


class TestRetry61(unittest.TestCase):
    def setUp(self):
        self.home = np.r_[pose([-.07,.01],-.07,4.5,62.,0),
                          pose([-.07,-.52],-.07,4.5,62.,0)]
        self.grip = pose([.07,-.25],-.16,1.90,65.,0)
        self.nominal = np.tile(self.home, (5,1))

    def make(self, c, choice, u=23, **opts):
        state = self.home.copy()
        state[_sl(int(c != 1))] = self.grip
        m = Retry61(choice,c,4+28*c+u,state,self.home,[.21,-.27],self.grip,
                    "empty",dict(pick=[.075,-.277],yaw=0.,pitch=65.,**opts))
        return m,state

    def run_move(self, c, choice, u=23, off=False, busy=False, **opts):
        m,last = self.make(c,choice,u,**opts)
        nom = self.nominal.copy()
        if busy:
            nom[:,6] = 1.9
        original = nom.copy()
        history, records = [], []
        for k in range(32):
            history.append(image(c,score=0. if off else .82))
            q = m.start+k
            out,note,meta = m.step(q,history,last,nom,last)
            self.assertEqual(out.shape,(5,14))
            self.assertTrue(np.isfinite(out).all())
            self.assertEqual(k,note["k"])
            self.assertEqual(k,meta["step"])
            self.assertLessEqual(m.start+meta["cost"]//5, 60 if c==0 else 118)
            self.assertEqual(meta["switched"],meta["arm"]!=m.original)
            json.dumps((note,meta),allow_nan=False)
            for a in (0,1):
                if a not in meta["arms"]:
                    np.testing.assert_array_equal(out[:,_sl(a)],nom[:,_sl(a)])
            if q >= m.end:
                self.assertEqual(meta["arms"],[])
            records.append((out,note,meta))
            last = out[-1].copy()
        np.testing.assert_array_equal(nom,original)
        return m,records

    def test_consensus_under_occlusion(self):
        f = image(1)
        self.assertIsNone(locate61([f],1))
        self.assertIsNone(locate61([f, image(1,x=.18)],1))
        self.assertIsNone(locate61([None,None],1,[f,f]))
        p,kind,n = locate61([None, f, None, image(1,x=.086)],1)
        self.assertEqual((kind,n),("fresh",2))
        np.testing.assert_allclose(p,[.0845,-.27],atol=1.e-7)
        self.assertEqual(locate61([None,f],1,[f,f])[1],"fresh_confirmed_by_history")

    def test_budget_and_ownership(self):
        for c in range(3):
            for u in range(23,33):
                for choice in (3,4,5):
                    m,rows = self.run_move(c,choice,u)
                    self.assertEqual(m.cost,20+sum(windows(u)))
                    self.assertEqual(m.switched,bool(c==2 and choice==5))
                    self.assertIsNone(rows[3][1]["target"])
                    self.assertIsNotNone(rows[4][1]["target"])
                    self.assertEqual(m.cost,20+sum(rows[4][1]["windows"]))
                    end = rows[m.cost//5-1][0][-1]
                    np.testing.assert_allclose(tcp(end[_sl(m.arm)]),tcp(self.home[_sl(m.arm)]),atol=1.e-6)

    def test_common_view_and_different_grasp(self):
        a,x = self.run_move(0,3)
        b,y = self.run_move(0,4)
        for i in range(4):
            np.testing.assert_allclose(x[i][0],y[i][0])
        np.testing.assert_array_equal(a.target["camera"],b.target["camera"])
        self.assertNotEqual(a.target["pitch"],b.target["pitch"])
        self.assertGreater(np.linalg.norm(b.target["adjust_mm"]),0.)

    def test_isolated_switch_and_busy_arm(self):
        for c in range(3):
            m,rows = self.run_move(c,5,isolated=True)
            self.assertTrue(m.switched)
            self.assertEqual(set(rows[4][2]["arms"]),{0,1})
            self.assertLess(min(out[:,7*m.arm+6].min() for out,_,_ in rows),2.)
            self.assertTrue(all(not row[2]["switched"] for row in rows[:4]))
        for opts in (dict(busy=True),dict(other_busy_until=88)):
            m,_ = self.run_move(2,5,**opts)
            self.assertFalse(m.switched)

    def test_no_target_and_clock(self):
        m,_ = self.run_move(1,5,off=True,isolated=True,history=[image(1),image(1)])
        self.assertIsNone(m.target)
        self.assertEqual(m.cost,50)
        self.assertFalse(m.switched)
        with self.assertRaises(ValueError):
            m.step(m.start,[],self.home,self.nominal,self.home)


if __name__ == "__main__":
    unittest.main()
