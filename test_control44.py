import unittest
import numpy as np
from types import SimpleNamespace
from control44 import arc,grasp_pose,target
from sort04 import interpolate
from stress44 import Stress
from moves43 import grab,path

class AdaptiveChecks(unittest.TestCase):
    def setUp(self):
        self.goals=np.array([[[.06,-.463],[.24,-.52]],[[.067,-.41],[.24,.02]],[[.104,-.376],[.24,-.26]]])
        self.ctrl=SimpleNamespace(leg='red',attempt=1,goals=self.goals,home=np.zeros((2,7)))

    def test_waypoint_moves_packet_endpoint(self):
        start,end=[np.arange(7,dtype=float)*v for v in (.01,.02)]
        base=interpolate(start,end,20)
        np.testing.assert_allclose(arc(start,end,20,0),base)
        res=arc(start,end,20,-.012)-base
        np.testing.assert_allclose(res[-1],0,atol=1e-12)
        self.assertAlmostEqual(res[9,2],-.012)
        self.assertAlmostEqual(res[4,2],-.006)
        np.testing.assert_allclose(res[:,[0,1,3,4,5,6]],0.)

    def test_mirror(self):
        a=grasp_pose(np.array([.12,-.46]),1,0)
        b=grasp_pose(np.array([.12,-.06]),0,1)
        self.assertLess(a[1],60)
        self.assertEqual(a[1],b[1])
        self.assertEqual(a[2],-b[2])
        self.assertGreater(target(self.goals,2,0)[1],target(self.goals,2,1)[1])

    def test_blind_recovery_only_masks_front(self):
        s=Stress('blind_retry')
        ims=[np.ones((2,2,3))]*3
        for q in range(35):
            front,left,right=s.camera(ims,q)
            self.assertEqual(bool(front.any()),not (25<=q<=31))
            self.assertTrue(left.all() and right.all() and ims[0].all())

    def test_contact_loss_has_no_forced_open(self):
        for case,jaw in [('weak',2.32),('weak30',2.30),('wrong',1.9)]:
            p=Stress(case)
            p.act(self.ctrl,'approach',np.zeros((5,14)),4)
            self.assertTrue(all(np.isclose(v[6],jaw) for s,v in p.track if s in ('squeeze','lift','check')))
            self.assertAlmostEqual(p.track[-1][1][0],.104 if case=='wrong' else .06)
            self.ctrl.attempt=2
            ref=np.zeros((5,14))
            self.assertIs(p.act(self.ctrl,'approach',ref,20),ref)
            self.ctrl.attempt=1
