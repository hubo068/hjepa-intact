"""Sensor boundary tests. Optional A10 validation also checks portable inference."""
import unittest,json
import numpy as np
from unittest.mock import patch
import verifier55 as V
import verifier54 as old
import fitver55 as fitver


class Verifier55Tests(unittest.TestCase):
    def setUp(self):
        self.s=np.zeros(14)
        self.s[7:10]=[.1,-.26,-.066]
        self.s[11]=np.pi/2
        self.s[13]=1.9
        self.im=np.zeros((60,80,3),np.uint8)
        self.det=np.zeros((3,2,3))
        self.f=V.frame(self.s,self.det,self.im,self.im,2)

    def test_schema(self):
        np.testing.assert_array_equal(self.f[:13],old.frame(self.s,self.det,self.im,self.im,2))
        self.assertEqual(len(self.f),len(V.BASE))
        self.assertEqual(len(V.features([self.f]*10)),len(V.NAMES))
        with self.assertRaises(ValueError):V.features([self.f]*9)
        with self.assertRaises(ValueError):V.frame(self.s,self.det,self.im,self.im,1)

    def test_dark_green_suppresses_paper(self):
        scores=[]
        for rgb in ([165,229,166],[48,106,30],[130,32,31]):
            x=self.im.copy()
            x[45:,30:50]=rgb
            scores.append(V.frame(self.s,self.det,self.im,x,2)[22])
        self.assertEqual(scores,[0.,1.,0.])

    def test_relative_motion_only(self):
        a=np.stack([self.f]*10)
        x=V.features(a)
        a[:,-2:]+=[30,-20]
        np.testing.assert_allclose(x,V.features(a))
        a[-1,-2]+=90
        a[-1,1]+=2
        y=V.features(a)
        self.assertAlmostEqual(y[V.NAMES.index('xy_move')],90)
        self.assertAlmostEqual(y[V.NAMES.index('jaw_reopened')],2)
        a[1]=np.nan
        np.testing.assert_allclose(V.features(a),y)
        a[-1]=np.nan
        with self.assertRaises(ValueError):V.features(a)

    def test_portable_forest(self):
        model=dict(classes=list(V.CLASSES),features=V.NAMES,
                   trees=[[[1,3.,1,2],[-1,1.,0.,0.,0.],[-1,0.,0.,0.,1.]]])
        model=json.loads(json.dumps(model))
        a=np.stack([self.f]*10)
        b=a.copy()
        b[-1,1]=4.5
        scores=[V.predict(model,z) for z in (a,b)]
        self.assertEqual(scores[0]['held'],1.)
        self.assertEqual(scores[1]['slip'],1.)
        np.testing.assert_allclose(V.probabilities(model,np.stack([V.features(a),V.features(b)])),
                                    [list(p.values()) for p in scores])

    def test_reject_mixed_splits(self):
        with patch.object(fitver,'history',return_value=([dict(seed=2)],None)):
            rows=[dict(seed=3),dict(seed=4)]
            with self.assertRaises(ValueError):fitver.adapt(rows,[3,4],[4])
            with self.assertRaises(ValueError):fitver.adapt(rows,[2,3,4],[])
            with self.assertRaises(ValueError):fitver.adapt(rows,[4,5],[])
            rows[0]['split']='test'
            with self.assertRaises(ValueError):fitver.adapt(rows,[3,4],[6])
        with self.assertRaises(AssertionError):
            fitver.predict_oof(None,np.zeros(3,dtype=int),np.array([1,2,2]),np.array([-1,-1,1]))

if __name__=='__main__':unittest.main()
