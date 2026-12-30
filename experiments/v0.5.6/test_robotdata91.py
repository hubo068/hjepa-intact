"""Synthetic alignment, scaling, causal history and imported Hand25 parity."""
import importlib.util
import unittest

import numpy as np
import robotdata91 as r


def sample(ids):
    n = len(ids)
    rng = np.random.default_rng(913)
    def zeros(*shape):
        return np.zeros((n, r.PACKETS, *shape), np.float32)
    y = rng.normal(size=(n,r.PACKETS,5,14)).astype(np.float32)
    prev = zeros(5,14)
    prev[:,1:] = y[:,:-1]/np.asarray(r.SCALE)
    prev[:,0] = rng.normal(size=(n,5,14))
    robot = rng.normal(size=(n,r.PACKETS,5,28)).astype(np.float32)
    views = zeros(3,384)
    views[:,:,0,0] = np.arange(r.PACKETS)
    return dict(seed=np.array(ids), y=y, prev=prev, robot=robot, views=views,
                goals=zeros(2,4), ids=zeros(2).astype(np.int64), skills=zeros(2).astype(np.int64),
                fix=zeros().astype(bool), teach=np.ones((n,r.PACKETS,2),bool),
                next_views=np.roll(views,-1,axis=1), far_views=np.roll(views,-4,axis=1),
                next_robot=np.roll(robot,-1,axis=1),
                next_valid=np.tile(np.arange(r.PACKETS)<113,(n,1)),
                far_valid=np.tile(np.arange(r.PACKETS)<110,(n,1)),
                object_future=zeros(2,2,6), object_valid=zeros(2,2), object_hold=zeros(2,2),
                object_lost=zeros(2,2), object_risk=zeros(2,2))


class Partitions(unittest.TestCase):
    def test_full_tracks_only(self):
        a,b=sample([1,2]),sample([3])
        a["teach"][1]=False
        self.assertEqual(r._roots(a,b).tolist(),[True,False])
        with self.assertRaises(ValueError):
            r._roots(a,sample([2]))
        a["teach"][1,0,1]=True
        with self.assertRaises(ValueError):
            r._roots(a,b)

    def test_shifted_history_rejected(self):
        x=sample([1])
        r._check(x)
        x["prev"][0,3,4,13]+=1.
        with self.assertRaisesRegex(ValueError,"actual issue"):
            r._check(x)

    def test_invalid_future_rejected(self):
        x=sample([1])
        x["next_views"][0,18,0,0]=20
        with self.assertRaisesRegex(ValueError,"view alignment"):
            r._check(x)

    def test_source_scope(self):
        files=r.inputs91()
        self.assertEqual(len(set(files)),34)
        self.assertFalse(any("screen" in k or "test" in k or "fix_" in k for k in files))
        self.assertEqual(34*r.STARTS,3638)
        self.assertEqual(set(r.INPUT),{"robot","prev","views","goals","ids","skills"})


@unittest.skipUnless(importlib.util.find_spec("torch"),"requires torch on the training host")
class Windows(unittest.TestCase):
    def setUp(self):
        import torch
        self.t=torch
        torch.manual_seed(911)

    def test_start_and_end_without_crossing(self):
        t=self.t
        v=t.arange(228).reshape(2,114)
        seq,flat=r.window91({"y":v},[1,0],[0,106])
        self.assertEqual(seq["y"].tolist(),[list(range(114,122)),list(range(106,114))])
        self.assertEqual(flat["y"].tolist(),list(range(114,121))+list(range(106,113)))
        for ix,j in (([0],[107]),([0],[-1]),([-1],[0]),([2],[0]),([1,1],[0]),([1],[.5])):
            with self.assertRaises(ValueError):
                r.window91({"y":v},ix,j)

    def test_training_only_moments_and_deployment_equivalence(self):
        t=self.t
        x={k:t.as_tensor(v) for k,v in sample([1,2]).items() if k!="seed"}
        x["ref"]=r.hand25(x,t.randn(2,163,5,35))
        stats=r._moments(x["y"][:1],x["ref"][:1])
        t.testing.assert_close(stats["absolute_mean"], x["y"][0].mean((0,1)))
        r._actions(x,stats)
        t.testing.assert_close(r.decode91(x["absolute"],stats,True),x["y"])
        t.testing.assert_close(r.decode91(x["action"],stats)+x["ref"],x["y"])
        t.testing.assert_close(x["history"][:,1:],x["action"][:,:-1])
        t.testing.assert_close(x["prev_absolute"][:,1:],x["absolute"][:,:-1])
        t.testing.assert_close(r.decode91(x["history"][:,0],stats),t.zeros(2,5,14))
        base={k:v[:,1] for k,v in x.items() if k in r.INPUT}
        t.testing.assert_close(x["history"][:,1],r.previous91(base,stats,x["ref"][:,0]))
        t.testing.assert_close(x["history"][:,0],r.previous91(base,stats))
        # Change a future target and its issued-history copy. No effect at this decision.
        old={k:v[:,:2].clone() for k,v in x.items() if k in ("history","prev_absolute")}
        x["y"][:,1]+=10.
        x["prev"][:,2]+=10./t.tensor(r.SCALE)
        r._actions(x,stats)
        for k,v in old.items():
            t.testing.assert_close(v,x[k][:,:2],rtol=0,atol=0)
        self.assertGreater(float(x["absolute"][:,1].max()),6.)

    def test_actual_hand25_formula(self):
        from policy72 import Feedback
        t=self.t
        model=Feedback("Hand25","Split").eval()
        inputs=dict(ids=t.tensor([[0,1],[55,162]]), skills=t.tensor([[0,1],[1,4]]),
                    goals=t.randn(2,2,4), robot=t.randn(2,5,28), prev=t.randn(2,5,14),
                    views=t.randn(2,3,384))
        with t.no_grad():
            model.beta.normal_()
            expected=model(**inputs)[4]
            t.testing.assert_close(r.hand25(inputs,model.beta),expected,rtol=0,atol=0)
            batched={k:v.unsqueeze(1) for k,v in inputs.items()}
            t.testing.assert_close(r.hand25(batched,model.beta)[:,0],expected,rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
