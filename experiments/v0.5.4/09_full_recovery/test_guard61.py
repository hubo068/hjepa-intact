"""Regression checks for measured-lag guarding. NumPy only, no simulator."""
import json
import unittest
from pathlib import Path
import numpy as np

from guard61 import Guard61, tip, forecast, separation, tips


def pose(x,y,z,g=4.5):
    return np.array([x-.154,y,z,0.,0.,0.,g])


def retry(c,k,point):
    return dict(c=c,k=k,target=dict(tip=point),windows=[70,25,30])


def scene(q, pick=(.10,-.25), other=(.07,-.46)):
    return dict(active=[dict(c=1,goal=[.21,.0],stage="carry"),
                        dict(c=2,pick=pick,stage="approach" if q<67 else "lift")],
                moves=[dict(c=1,arm=0,switched=False,step=q-55,choice=2,cost=145)],
                retries=[retry(1,q-55,other)])


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.home = np.r_[pose(-.049,.007,-.047),pose(-.049,-.525,-.047)]
        self.g = Guard61(self.home)

    def run_q(self,q,last,request,state,meta):
        old = request.copy()
        out, info = self.g.apply(q,last,request,state,meta)
        self.assertEqual(out.shape,(5,14))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(old,request)
        self.assertEqual(info["changed"],not np.array_equal(out,old))
        json.dumps(info,allow_nan=False)
        if info["changed"]:
            j = info["arm"]
            np.testing.assert_array_equal(out[:,7-7*j:14-7*j],old[:,7-7*j:14-7*j])
            np.testing.assert_array_equal(old[:,7*j:7*j+7],info["before"])
        return out,info

    def test_clock_and_idle(self):
        p=np.tile(self.home,(5,1))
        for q in range(118):
            _,v=self.run_q(q,self.home,p,self.home,{})
            self.assertFalse(v["changed"])

    def test_swept_gap_and_lag(self):
        # Endpoints pass but a segment crosses. All quantities in metres.
        path=np.array([[[.15,0.,0.],[0.,0.,0.]],[[-.15,0.,0.],[0.,0.,0.]]])
        self.assertAlmostEqual(separation(path),0.)
        left=np.array([0.,-.3,-.1])
        right=np.array([.16,-.3,-.1])
        request=np.tile(np.array([left,right]),(5,1,1))
        measured=np.array([left+[.08,0.,0.],right])
        self.assertAlmostEqual(forecast(request[0],measured,request),.08)
        self.assertAlmostEqual(forecast(request[0],request[0],request),.16)

    def test_early_outside_and_lift_to_carry(self):
        # Same retry clock as the old close pass. Synthetic coordinates.
        old=np.r_[pose(.02,-.382,-.10),self.home[7:]]
        state=old.copy()
        state[1]+=.035
        for q in range(60,66):
            req=np.tile(np.r_[pose(.07,-.46,-.158),pose(.10,-.25,-.158)],(5,1))
            out,n=self.run_q(q,old,req,state,scene(q))
            self.assertTrue(n["entry"])
            if q==60:
                self.assertAlmostEqual(n["tracking_mm"],35.)
                np.testing.assert_allclose(out[:,7:],np.tile(old[7:],(5,1)))
            elif q<63:
                self.assertTrue((tip(out[:,7:])[:,0]<=-.075+1e-9).all())
                self.assertTrue((tip(out[:,7:])[:,2]>=.012-1e-9).all())
            elif q==65:
                np.testing.assert_allclose(out[:,7:],req[:,7:])
            state=old=out[-1]
        old=np.r_[pose(.10,-.405,-.158,1.9),pose(.10,-.25,-.158,1.88)]
        # Simulate a feedback controller repeating its displaced wrist. A
        # naively additive offset would drift another 42 mm per packet.
        for q in range(75,84):
            req=np.tile(old,(5,1))
            out,n=self.run_q(q,old,req,old,scene(q))
            np.testing.assert_array_equal(out[:,13],req[:,13])
            self.assertGreaterEqual(tip(out[-1,7:])[0],.058-1.e-10)
            if q>=77:self.assertAlmostEqual(tip(out[-1,7:])[0],.058)
            if q==83:np.testing.assert_array_equal(out[:,7:],req[:,7:])
            old=out[-1]

    def test_close_retry_retreat_latched(self):
        old=np.r_[pose(.10,-.245,-.155),self.home[7:]]
        p=np.tile(old,(5,1))
        for q in range(60,69):
            meta=scene(q,other=(.1,-.245) if q==60 else (.1,-.51))
            out,n=self.run_q(q,old,p,old,meta)
            self.assertTrue(n["aborted"])
            self.assertEqual(n["abort_q"],60)
            if q==60:
                np.testing.assert_allclose(out[-1,:2],old[:2])
                self.assertGreater(out[-1,2],old[2])
            old=out[-1]
        np.testing.assert_allclose(old[:7],self.home[:7])

    def test_closed_hand_cannot_be_aborted(self):
        old=np.r_[pose(.1,-.245,-.155,1.8),self.home[7:]]
        p=np.tile(old,(5,1))
        out,n=self.run_q(60,old,p,old,scene(60,other=(.1,-.245)))
        self.assertFalse(n["aborted"])
        np.testing.assert_array_equal(out[:,6],p[:,6])

    def test_nominal_released_clearance(self):
        old=np.r_[pose(.12,-.33,-.216,1.9),pose(.21,-.34,-.18,4.5)]
        p=np.tile(old,(5,1))
        meta=dict(active=[dict(c=0,stage="clear")])
        out,n=self.run_q(43,old,p,old,meta)
        self.assertEqual(n["mode"],"clear")
        self.assertEqual(n["arm"],1)
        self.assertGreater(tip(out[-1,7:])[2],tip(old[7:])[2])
        np.testing.assert_array_equal(out[:,13],p[:,13])
        _,n=self.run_q(53,old,p,old,meta)
        self.assertFalse(n["changed"])

    def test_switched_arm_takes_priority_over_stale_retry(self):
        old=np.r_[pose(.10,-.32,-.15),pose(.12,-.20,-.15)]
        p=np.tile(old,(5,1))
        meta=scene(89)
        meta["moves"].append(dict(c=2,arm=0,switched=True,step=4,choice=5,cost=145))
        meta["retries"].append(retry(2,4,(.12,-.3)))
        out,n=self.run_q(89,old,p,old,meta)
        self.assertTrue(n["switched"])
        self.assertEqual((n["c"],n["arm"],n["mode"]),(2,0,"switch_raise"))
        np.testing.assert_array_equal(out[:,7:],p[:,7:])
        meta["moves"][-1]["step"]=29
        _,n=self.run_q(114,old,p,old,meta)
        self.assertFalse(n["changed"])


if __name__=="__main__":
    unittest.main()
