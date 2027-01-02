"""No access to training, development or sealed test data."""
import importlib.util
import json
import unittest

import numpy as np

import mt128 as m


class Training(unittest.TestCase):
    def test_matching_and_budget(self):
        plan = m.design()
        self.assertEqual(plan,json.loads(json.dumps(plan)))
        self.assertEqual((plan["jobs"],plan["updates"]),(38,5400))
        self.assertTrue(set(m.X.OBS).isdisjoint(set(m.old.AUX)|{"ep","t","action","raw"}))
        roots = {name:{"6":list(range(6)),"48":list(range(48))} for name in m.TASKS}
        data = dict(task=np.repeat(np.arange(3),96),ep=np.tile(np.repeat(np.arange(48),2),3))
        all_jobs = {}
        for seed in m.SEEDS:
            for k,group,targets,ix,parent in m.jobs(data,roots,seed):
                self.assertNotIn(k,all_jobs)
                self.assertTrue(parent is None or parent in all_jobs)
                all_jobs[k] = ix
            for n in m.SHOTS:
                for t in range(3):
                    single = all_jobs[m.key(seed,n,"MT1",t)]
                    self.assertEqual(set(data["ep"][single].ravel()),set(range(n if t else 48)))
                    for g in ("MT2","MT3","MT4"):
                        np.testing.assert_array_equal(single,all_jobs[m.key(seed,n,g,t)][:,8*t:8*t+8])
                self.assertTrue((data["task"][all_jobs[f"{seed}_{n}_Sequential"]]==2).all())
                self.assertEqual(np.bincount(data["task"][all_jobs[f"{seed}_{n}_Replay"]].ravel()).tolist(),
                                 [360,360,1440])
        self.assertEqual(len(all_jobs),38)
        self.assertEqual(sum(map(len,all_jobs.values())),5400)

    def test_pairing_and_sign(self):
        details = {}
        for seed in m.SEEDS:
            for n in m.SHOTS:
                for group in m.KINDS:
                    for i,t in enumerate(m.TASKS):
                        k = m.key(seed,n,group,i)
                        rows = details.setdefault(k,{"scores":{}})["scores"]
                        rows[t] = {metric:[i+1.+(group=="MT4")]*12 for metric in m.X.METRICS}
                for suffix in ("Replay","Sequential","Replay_mid","Sequential_mid"):
                    details[f"{seed}_{n}_{suffix}"] = details[m.key(seed,n,"MT3",0)]
        stats = m.summarize(details)
        self.assertEqual(len(stats["tests"]),18)
        self.assertEqual(stats["tests"]["6_MT4-MT1_buttons"]["higher"],12)
        self.assertEqual(stats["tests"]["48_MT3-MT1_fruit"]["p"],1)
        self.assertEqual(stats["means"]["48"]["MT4"]["worst_mm"],4)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
    def test_branches_and_causal_policy(self):
        import torch
        torch.set_num_threads(2)
        names = list(m.KINDS)
        first = None
        for group in names:
            net = m.model(12801,group)
            h = m.old.fingerprint(net.control.actor)
            if first is None:
                first = h
            self.assertEqual(h,first)
            x = {k:torch.randn(6,5,14) for k in ("history","prev_action","tracking","state_seq")}
            x.update(task=torch.arange(6)%3,dino_seq=torch.randn(6,5,3,384),
                     time_seq=torch.arange(5)[None].expand(6,5)*.05,valid_seq=torch.ones(6,5,dtype=torch.bool))
            obs = net(**x)[0].detach()
            self.assertEqual(obs.shape,(6,5,14))
            b = dict(x,action=torch.randn_like(obs),future_state=torch.randn(6,14),
                     future_dino=torch.randn(6,3,384),long_dino=torch.randn(6,3,384),
                     long_valid=torch.ones(6,dtype=torch.bool))
            loss,parts = m.old.objective(net,"Split",b)
            self.assertEqual(set(parts),{"direct","regularizer","forward","future_inverse","long_inverse"})
            loss.backward()
            for label,module in m.active(net,group).items():
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()
                                       if p.grad is not None),0,label)
            b["future_state"] *= 3
            b["future_dino"].zero_()
            torch.testing.assert_close(net(**x)[0].detach(),obs,rtol=0,atol=0)
