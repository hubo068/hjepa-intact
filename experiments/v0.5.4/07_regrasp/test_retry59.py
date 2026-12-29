"""CPU checks for the experimental controller, both release branches and clock."""
import unittest
from unittest.mock import patch
import numpy as np
from controller59 import assist
from retryplus59 import repick,windows
from moves43 import pose
from timing58 import tcp
from seat59 import release
from schedule59 import assignments,CONDITIONS
from study59 import FRESH

class Tests(unittest.TestCase):
    def test_schedule(self):
        matrix=assignments()
        self.assertEqual(len(matrix),52)
        self.assertEqual(len(set(FRESH)),40)
        self.assertEqual(len(set((g,k) for g,k,b,s,sd in matrix)),52)
        for b in range(4):
            self.assertCountEqual([(s,sd) for g,k,idx,s,sd in matrix if idx==b],CONDITIONS)

    def test_deadlines(self):
        for u in range(20,33):
            n,m,k=windows(u)
            self.assertGreaterEqual(n,55)
            self.assertGreaterEqual(m,20)
            self.assertEqual((n+m+k)%5,0)
            packets=4+(n+m+k)//5
            self.assertLessEqual(4+u+packets,60)
            self.assertLessEqual(60+u+packets,116)
        for u in (19,33):
            with self.assertRaises(ValueError):windows(u)

    def test_grip_authority(self):
        last=pose([.10,-.32],-.216,1.9)
        lock={}
        raw=np.tile(last,(5,1))
        for u in range(23):
            req=assist(raw.copy(),last,lock,u,'steady')
            np.testing.assert_array_equal(req[:,:6],raw[:,:6])
            count=0 if u<12 else (2 if u==12 else 5)
            self.assertEqual(int((req[:,6]==1.88).sum()),count)
        np.testing.assert_array_equal(assist(raw.copy(),last,lock,22,'free'),raw)

    def test_all_retries(self):
        h=pose([-.049,-.525],-.047,4.5,pitch=0)
        p=pose([.04,-.3],-.106,4.5)
        visual=np.array([.085,-.3,-.220],np.float32);dest=np.array([.203,-.302])
        with patch('retryplus59.lookup',return_value=visual),patch('retryplus59.acquire',return_value=None):
            for u in range(20,33):
                for c in range(3):
                    n,m,k=windows(u)
                    moves,target=repick(p,h,c,[],dest,u)
                    self.assertIsNotNone(target)
                    self.assertEqual(moves.shape,((n+m+k)//5,5,7))
                    self.assertTrue(np.isfinite(moves).all())
                    np.testing.assert_allclose(moves[-1,-1],h,atol=1.e-8)
                    if c!=2:continue
                    for variant,z in [('dwell',-.193),('seat',-.202)]:
                        adjusted=release(moves,dest,h,u,variant)
                        np.testing.assert_array_equal(adjusted[:n//5],moves[:n//5])
                        np.testing.assert_allclose(adjusted[-1,-1],h,atol=1.e-8)
                        tip=tcp(adjusted.reshape(-1,7)[n+m+4])
                        np.testing.assert_allclose(tip,np.r_[dest,z],atol=1.e-8)

    def test_no_target(self):
        h=pose([-.049,-.525],-.047,4.5,pitch=0)
        with patch('retryplus59.lookup',return_value=None):
            moves,target=repick(h,h,2,[],[.2,-.25],20)
            self.assertIsNone(target)
            np.testing.assert_allclose(moves,np.tile(h,(30,5,1)),atol=1.e-8)

if __name__=='__main__':unittest.main()
