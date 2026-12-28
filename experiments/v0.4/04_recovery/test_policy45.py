import unittest
import numpy as np
from contact45 import weak_visible,tip_risk
from protocol45 import ROUNDS,METHODS,schedule
from control45 import tasks,attitude

class PolicyTests(unittest.TestCase):
    def test_paired_layouts(self):
        plans=[schedule(i) for i in range(4)]
        for k in range(15):
            self.assertEqual(len({p['seeds'][k] for p in plans}),1)
            self.assertEqual(len({p['cases'][k] for p in plans}),1)
            self.assertEqual(set(p['variants'][k] for p in plans),set(METHODS))
        self.assertEqual(len(set(sum(ROUNDS,[]))),12)
        self.assertTrue(all(x>=100000 for x in sum(ROUNDS,[])))

    def test_contact_risk(self):
        self.assertTrue(weak_visible(2.32,.00026,[1,0,0],0))
        self.assertFalse(weak_visible(1.9,.00026,[1,0,0],0))
        self.assertFalse(weak_visible(2.32,.00026,[0,0,0],0))
        hist=[(.002,[.23,0,0]),(.001,[.77,0,0]),(.00022,[0,0,0])]
        self.assertTrue(tip_risk(hist,0))
        self.assertFalse(tip_risk(hist,1))
        self.assertFalse(tip_risk(hist[:2],0))

    def test_switch_without_seed(self):
        g=np.zeros((3,2,2))
        g[:,0]=[[.105,-.246],[.094,-.308],[.093,-.449]]
        for variant in METHODS:
            self.assertEqual(tasks(g,variant)[:2],[(0,0,'handoff'),(0,1,'receive')])
        self.assertEqual(tasks(g,'switch')[0],(1,0,'yellow'))
        self.assertEqual(attitude(g[0,0],1,0,[g[1,0]],'red','direct',False),(55,90))
        g[0,0,1]=-.42
        self.assertEqual(tasks(g,'geometry')[0],(0,1,'red'))
