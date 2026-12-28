"""Protocol invariants and per-step score checks, including discontinuous tracking."""
import unittest
import numpy as np
from score51 import pick_score
from study51 import SEEDS,plan
from lane51 import DEV
from evidence51 import paired

class Probe(unittest.TestCase):
    def test_no_data_overlap(self):
        self.assertEqual(len(set(SEEDS)),120)
        self.assertFalse(set(SEEDS)&set(DEV))
        self.assertGreaterEqual(min(SEEDS),5_000_000)
        rows=plan('unit',SEEDS[:20])
        self.assertEqual(len(rows),72)
        for g in range(4):
            self.assertEqual(sum(j['gpu']==g for j in rows),18)
        for method in set(j['method'] for j in rows):
            runs=[j for j in rows if j['method']==method and j['mode'] in ('free','geometry')]
            pairs={(s,j['color']) for j in runs for s in j['seeds']}
            self.assertEqual(len(pairs),40)
            self.assertTrue(all(j['arm']==1 for j in runs))
            for j in runs:
                self.assertEqual(j['seeds'],SEEDS[j['half']*10:j['half']*10+10])
    def test_dense_tcp_breaks_false_streak(self):
        obs=np.zeros((10,14))
        obs[:,7+4]=np.pi/2
        obs[:,7+2]=.154
        pts=np.zeros((50,3,3))
        pts[20:35,0,2]=.02
        issued=np.repeat(obs[:,None,:],5,axis=1)
        self.assertTrue(pick_score(pts,obs,issued,1,0,centers=True)['success'])
        track=np.repeat(obs,5,axis=0)
        track[28,7]=.12
        dense=pick_score(pts,obs,issued,1,0,centers=True,measured_steps=track)
        self.assertFalse(dense['success'])
        self.assertEqual(dense['held_steps'],8)
        track[29,7]=.12
        with self.assertRaises(AssertionError):
            pick_score(pts,obs,issued,1,0,centers=True,measured_steps=track)
    def test_layout_pairing(self):
        a={(s,c):int(c==0) for c in (0,2) for s in range(20)}
        b={k:1-x for k,x in a.items()}
        d=paired(a,b)
        self.assertEqual((d['layouts'],d['gain'],d['loss'],d['pp']),(20,20,20,0.))
        self.assertIsNone(d['ci95_pp'])
