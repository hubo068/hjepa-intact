import unittest
import numpy as np
from audit44 import audit_grasps,paired
from speed44 import Faster,clearance
from moves43 import grab,place
from protocol44 import settings

class AuditChecks(unittest.TestCase):
    def setUp(self):
        stages=['settle']*4+['close']*2+['lift']*2+['carry']*2+['lower','open']
        self.rows=[dict(stage=s,color=0,arm=1,events=[],sent=np.full((5,14),1.9),attempt=1) for s in stages]
        self.xyz=np.zeros((60,3,3))

    def test_slip_before_release(self):
        self.xyz[35:47,0,2]=.036
        g=audit_grasps(self.rows,self.xyz)[0]
        self.assertEqual(g['slip_step'],48)
        self.assertTrue(g['held'])
        self.assertFalse(g['wrong'])
        self.rows[8]['sent'][:,-1]=3.
        self.assertIsNone(audit_grasps(self.rows,self.xyz)[0]['slip_step'])

    def test_planned_lower_excluded(self):
        self.xyz[35:51,2,2]=.042
        g=audit_grasps(self.rows,self.xyz)[0]
        self.assertTrue(g['wrong'])
        self.assertIsNone(g['slip_step'])
        self.assertEqual(g['highest'],'green')

    def test_pairing(self):
        for u,v in [('rules','both'),('waypoint','recovery')]:
            self.assertEqual(settings(u)['SEEDS44'],settings(v)['SEEDS44'])
        seeds=[s for u in ('rules','waypoint') for s in settings(u)['SEEDS44'].split(',')[6:]]
        self.assertEqual(len(set(seeds)),12)
        data=[dict(variant=v,case='clean',seed=23,success=v=='both',layout=[[0,0,0]],settled=[[0,0,0]]) for v in ['rules','both']]
        self.assertEqual(paired(data)['gains'],[[23,'clean']])
        with self.assertRaises(AssertionError):paired(data+data)

    def test_two_arms(self):
        ctrl=Faster('rules',None)
        ctrl.home=np.array([[-.203,.0068,-.047,0,0,0,4.5],[-.203,-.525,-.047,0,0,0,4.5]])
        ctrl.last=ctrl.home.copy()
        ctrl.last[1]=place([.209,-.30])[-1][2]
        ctrl.arm=1
        ctrl.leg='green'
        ctrl.event('lost_contact')
        self.assertEqual(list(ctrl.move([('retreat',30,ctrl.home[1])])),[])
        ctrl.arm=0
        ctrl.leg='yellow'
        tr=np.concatenate([cmd for _,cmd in ctrl.move(grab([.061,-.417],52,-25,approach=35)[:3])])
        self.assertAlmostEqual(clearance(tr[:,:7],tr[:,:7]),0)
        self.assertGreater(clearance(tr[:,:7],tr[:,7:]),.145)
        self.assertEqual(ctrl.events[-1]['kind'],'overlap')
        self.assertLessEqual(abs(np.diff(tr[:,[0,1,2,7,8,9]],axis=0)).max(),.021)
        np.testing.assert_allclose(ctrl.last[1],ctrl.home[1],atol=1e-7)
