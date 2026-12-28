import unittest
import numpy as np
from sort04 import Sort,backproject,locate

def layout():
    rgb=np.array([[[774,375],[901,266]],[[355,372],[360,267]],[[729,393],[631,268]]])
    return np.dstack([rgb/[1280,720],np.full((3,2),.92)]).astype(np.float32)

def home():
    return np.array([-.2031,.0068,-.0471,0,0,0,0,-.2031,-.5252,-.0471,0,0,0,0])

class SortCheck(unittest.TestCase):
    def test_projection(self):
        np.testing.assert_allclose(backproject([.5,.5],-.22),[.11736,-.25918],atol=.0002)
        est=locate([layout()]*3)
        np.testing.assert_allclose(est[:,0],[[.0996,-.3749],[.1029,-.0061],[.0816,-.3345]],atol=.005)

    def test_refuse_missing_moving_and_out_of_bounds(self):
        a=layout()
        self.assertIsNone(locate([a,a]))
        for idx,value in [((2,1,2),0),((0,0,0),.65)]:
            b=a.copy()
            b[idx]=value
            self.assertIsNone(locate([b,a,a]))
        b=a.copy()
        b[1,0,1]=.08
        self.assertIsNone(locate([b,b,b]))
        s=Sort()
        for _ in range(10):
            name,x=s.step(np.zeros_like(a),home())
        self.assertEqual(name,'observe')
        np.testing.assert_allclose(x[:,:3],np.tile(home()[:3],(5,1)))

    def test_packet_order_and_locked_paper(self):
        ctrl=Sort()
        state=home()
        plans=[]
        stages=[]
        for i in range(116):
            d=layout()
            if i>45: d[:2,0]=d[:2,1]
            if i>98: d[2,0]=d[2,1]
            if i>5: d[:,1]=0
            stage,x=ctrl.step(d,state)
            plans.extend(ctrl.events)
            stages.append(stage)
            self.assertEqual(x.shape,(5,14))
            self.assertTrue(np.isfinite(x).all())
            self.assertLess(np.abs(np.diff(np.vstack([state,x])[:,[0,1,2,7,8,9]],axis=0)).max(),.021)
            state=x[-1]
        self.assertEqual([(p['color'],p['arm']) for p in plans],[('yellow',0),('red',1),('green',1)])
        self.assertTrue(plans[1]['across'])
        np.testing.assert_allclose(plans[2]['paper'],backproject(layout()[2,1,:2],-.233))
        self.assertIn('idle+release',stages)
        self.assertEqual(stages[-1],'observe')

    def test_reobserve_after_displacement(self):
        ctrl=Sort()
        ctrl.goals=locate([layout()]*3)
        ctrl.active=[0]
        ctrl.attempts[0]=1
        d=layout()
        d[:,0,:2]=np.array([[811,413],[757,324],[736,269]])/[1280,720]
        ctrl.history=[d]*3
        self.assertTrue(ctrl.refresh())
        self.assertIn(0,ctrl.remaining)
        self.assertIn(2,ctrl.completed)
        np.testing.assert_allclose(ctrl.goals[1,0],backproject(d[1,0,:2],-.22))
        d[1,0,2]=0
        self.assertFalse(ctrl.refresh())

    def test_limit_attempts(self):
        ctrl=Sort()
        ctrl.goals=locate([layout()]*3)
        ctrl.last=home().reshape(2,7)
        ctrl.attempts=[2,2,2]
        ctrl.plan()
        self.assertFalse(ctrl.queue)

    def test_tracking_guard(self):
        ctrl=Sort()
        st=home()
        for _ in range(19):
            stage,x=ctrl.step(layout(),st)
            st=x[-1].copy()
        lag=st.copy()
        lag[2]+=.018
        stage,x=ctrl.step(layout(),lag)
        self.assertEqual(stage,'tracking')
        np.testing.assert_allclose(x,np.tile(st,(5,1)))
        self.assertEqual(ctrl.step(layout(),st)[0],'close+close')
