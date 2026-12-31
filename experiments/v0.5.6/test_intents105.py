import unittest
import torch
from intents105 import masks,averages,nearest,observation,ds


class Goals(unittest.TestCase):
    def test_observation(self):
        x={k:0 for k in ds.INPUT}
        self.assertEqual(observation(dict(x,y=1,object_hold=1,next_views=1)),x)

    def test_no_future_boundary_or_inactive_leak(self):
        ids=torch.tensor([[[1,0],[2,0],[3,0],[4,0],[5,0],[6,0]]])
        s=torch.tensor([[[1,0],[1,0],[1,0],[1,0],[2,0],[1,0]]])
        d=masks(dict(ids=ids,skills=s),torch.ones_like(ids))
        self.assertEqual([int(d[k].sum()) for k in ("all","same","cross","idle")],[6,1,2,3])
        ids[0,1,0]=55
        self.assertEqual(int(masks(dict(ids=ids,skills=s),s)["same"].sum()),0)

    def test_retrieval_masks_other_assignments(self):
        z=torch.zeros(1,2,2)
        ids=torch.ones(1,2,2)
        bank=torch.cat([z+1,z+2])
        tag=torch.cat([ids+1,ids])
        tag[1,1]+=1
        ix,valid=nearest(z,ids,bank,tag)
        self.assertEqual(valid.tolist(),[[True,False]])
        self.assertEqual(int(ix[0,0]),1)

    def test_stats_include_5th_step_and_both_arms(self):
        x=torch.zeros(2,1,2,5,7)
        x[0,0,1,4,2]=.01
        a=averages(x,x,torch.ones(2,1,2,dtype=torch.bool))
        self.assertEqual(a["n"],4)
        self.assertAlmostEqual(a["mean"][0],.5)
        self.assertAlmostEqual(a["mean"][1],2.5)
