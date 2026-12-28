"""Tests of paired first-episode comparisons, using synthetic binary outcomes only."""
import unittest
from math import isclose
from lane50 import JOBS,SAMPLE
from factorial50 import ORDER,effects,same_frame,quality

class Factorial(unittest.TestCase):
    def test_arms(self):
        self.assertEqual(len(JOBS),52)
        for m in ORDER:
            boxes=[j for j in JOBS if j['method']==m]
            self.assertEqual([s for b in boxes for s in b['seeds']],SAMPLE)
            self.assertEqual({sum(len(j['seeds']) for j in boxes if j['gpu']==g) for g in range(4)},{24,28})
        self.assertEqual(len(set(SAMPLE)),100)
        for s in SAMPLE:
            self.assertEqual({j['gpu'] for j in JOBS if s in j['seeds']},set(range(4)))

    def test_additive(self):
        a,p=effects([[0,1,0,1]]*3+[[1,1,0,0]])
        self.assertEqual(a['action']['pp'],75.)
        self.assertEqual(a['recovery']['pp'],-25.)
        self.assertEqual(a['joint']['pp'],50.)
        self.assertEqual(a['interaction']['pp'],0.)
        self.assertEqual(p['noactor__full']['down'],1)
        self.assertEqual(p['noactor__full']['up'],3)
        self.assertTrue(isclose(p['noactor__full']['p'],.625))
        self.assertTrue(isclose(p['noactor__masked']['p'],.25))

    def test_joint_only(self):
        a,p=effects([[0,0,0,1]])
        self.assertEqual(a['interaction']['pp'],100.)
        self.assertEqual(a['action']['pp'],50.)
        self.assertEqual(a['recovery']['pp'],50.)
        self.assertEqual(a['joint']['ci95'],[100,100])
        self.assertEqual(p['noactor__masked']['p'],1.)

    def test_disagree_and_tie(self):
        a,p=effects([[1,0,0,1],[0,1,1,0]])
        self.assertTrue(all(v['pp']==0 for v in a.values()))
        self.assertEqual(a['interaction']['ci95'],[-200,200])
        self.assertEqual(a['joint']['ci95'],[0,0])
        self.assertEqual(p['noactor__masked']['p'],1.)

    def test_unknown(self):
        for x in [[],[[1,0,0]],[[1,0,1,None]],[[1,1,0,2]]]:
            with self.assertRaises(ValueError):effects(x)

    def test_guard(self):
        x=dict(scores={'task':.6,'noactor':.1},rule='loaded',truth=0,step=30,color=1,phase='carry')
        rows=[dict(seed=1,variant='full',checks=[dict(x,gap=.001),dict(x,gap=.0003)])]
        d=same_frame(rows)
        self.assertEqual(d['counts']['raw_worse'],2)
        self.assertEqual(d['counts']['stop_worse'],1)
        self.assertEqual(len(d['changed']),1)

    def test_reset_checks(self):
        q=dict(layout=[[0,0,0,0,0,0,1]],settled=[[1,2,3]],xyz0=[[1,2,3]],xyz4=[[1,2,3]],
               det0=[[[.5,.5,1.]]],det4=[[[.5,.5,1.]]],goals=[[[1,2]]],acquire_step=20)
        a=quality([q]*3+[dict(q,det4=[[[.5,.5,0.]]],goals=None,xyz4=[[1,2.001,3]])])
        self.assertEqual(a['acquired'],3)
        self.assertEqual(a['mismatched_4'],1)
        self.assertAlmostEqual(a['robot_4_mm'],1)
        self.assertNotIn('target_mm',a)

if __name__=='__main__':
    unittest.main()
