import unittest
import torch
from policy116 import Phase
import fit116


class Tests(unittest.TestCase):
    def test_no_time_input(self):
        m=Phase()
        x=dict(ids=torch.tensor([[1,0],[54,101],[109,55],[0,162]]),
               robot=torch.randn(4,5,28),prev=torch.randn(4,5,14),
               skills=torch.randint(5,(4,2)),goals=torch.randn(4,2,4))
        labels=m.assignment(x["ids"])
        z=m.estimate(x)
        y=dict(x,ids=torch.tensor([[54,0],[25,55],[162,87],[0,109]]),skills=(x["skills"]+2)%5)
        self.assertTrue(torch.equal(m(y),m(x)))
        self.assertTrue(torch.equal(z["ids"],m.estimate(y)["ids"]))
        self.assertTrue(torch.equal(z["skills"],m.estimate(y)["skills"]))
        self.assertTrue(torch.equal(labels,m.assignment(z["ids"])))
        self.assertFalse(z["skills"][x["ids"]==0].any())
        loss,terms=m.objective(x)
        loss.backward()
        self.assertGreater(m.net[0].weight.grad.norm().item(),0)
        self.assertFalse(torch.equal(m(dict(x,prev=x["prev"]+1)),m(x)))

    def test_assignment(self):
        all_jobs=[]
        for rank in range(3):
            jobs=list(fit116.slots(rank))
            for g,s in jobs:
                if g=="Clock":self.assertLess(jobs.index(("Zero",s)),jobs.index((g,s)))
            all_jobs+=jobs
        self.assertCountEqual(all_jobs,fit116.KEYS)
        self.assertEqual(len(all_jobs),24)
        self.assertEqual(fit116.UPDATES,22800)
