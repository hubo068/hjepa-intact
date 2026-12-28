"""Synthetic unit tests, no simulation or demonstration files needed."""
import json
import unittest
import numpy as np

from verifier54 import CLASSES, NAMES, frame, fit, metrics, predict, truth, _features, _tcp


class Verifier54Test(unittest.TestCase):
    def setUp(self):
        self.p=np.zeros((140,3,3))
        self.m=np.zeros((140,14))
        self.m[:,9]=.154
        self.m[:,11]=np.pi/2
        self.m[:,13]=2.
        self.p[:,2,0]=.15
        self.det=np.zeros((3,2,3))
        self.im=np.zeros((36,64,3),np.uint8)

    def test_truth_current_not_peak(self):
        p,m=self.p,self.m
        self.assertEqual(truth(p,m,0),"miss")
        p[60:,0,2]=.02
        m[60:,9]+=.02
        p[61:,0,0]=np.linspace(0,.1,79)
        m[61:,7]=p[61:,0,0]
        self.assertEqual(truth(p,m,0),"held")
        self.assertEqual(truth(p,m,2),"miss")
        p[-1,0,2]=0.
        self.assertEqual(truth(p,m,0),"descent")
        m[-1,7]+=.11
        self.assertEqual(truth(p,m,0),"slip")
        self.assertEqual(truth(p[:135],m[:135],0),"held")
        # If it was never near the hand while high, it cannot have slipped.
        m[60:,7]+=.30
        self.assertEqual(truth(p,m,0),"miss")

    def test_no_future_history_or_previous_attempt(self):
        p,m=self.p,self.m
        p[120:136,0,2]=.027
        self.assertEqual(truth(p[:119],m[:119],0),"miss")
        self.assertEqual(truth(p,m,0),"descent")
        idx=np.r_[:20,136:140]
        self.assertEqual(truth(p[idx],m[idx],0),"miss")
        with self.assertRaises(ValueError):truth(p,m[:-1],0)
        m[0,0]=np.nan
        with self.assertRaises(ValueError):truth(p,m,2)

    def test_color_and_pose_inputs(self):
        s=self.m[0].copy()
        s[7:10]=[.1,-.26,-.066]
        np.testing.assert_allclose(_tcp(s),[.1,-.26,-.22])
        red=self.im.copy()
        red[:,:,0]=180
        a=frame(s,self.det,red,red,0)
        b=frame(s,self.det,red,red,2)
        self.assertGreater(a[2],b[2])
        self.assertGreater(a[8],b[8])
        self.assertEqual(a[0],b[0])
        with self.assertRaises(ValueError):frame(s,self.det,self.im.astype(float),red,2)
        with self.assertRaises(ValueError):frame(s,self.det,self.im,red,1)

    def test_stride_and_online_json(self):
        f=frame(self.m[0],self.det,self.im,self.im,0)
        frames=[f+i for i in range(15)]
        other=[None]*10
        for i in (-10,-7,-4,-1):other[i]=frames[i]
        x=_features(frames)
        np.testing.assert_array_equal(x,_features(other))
        self.assertEqual(x[0],frames[-1][0])
        self.assertEqual(x[-2],9.)
        with self.assertRaises(ValueError):_features(frames[-9:])
        X=np.random.default_rng(1).normal(size=(32,len(NAMES)))
        y=np.arange(len(X))%4
        model=json.loads(json.dumps(fit(X,y),allow_nan=False))
        self.assertEqual(predict(model,frames),predict(model,other))
        probs=predict(model,frames)
        self.assertEqual(list(probs),list(CLASSES))
        self.assertAlmostEqual(sum(probs.values()),1.)
        robot=fit(X,y,True)
        for name,w in zip(NAMES,robot["coef"]):
            if not name.startswith(("height","jaw")):self.assertTrue(all(a==0 for a in w))

    def test_sparse_confusion(self):
        r=metrics(np.array([0,0,1,2]),np.array([0,1,0,0]))
        self.assertEqual(r["false_held"],2)
        self.assertEqual(r["missed_held"],1)
        self.assertIsNone(r["recall"]["slip"])
        self.assertEqual(r["accuracy"],.25)


if __name__=="__main__":
    unittest.main()
