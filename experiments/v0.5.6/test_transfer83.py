"""Offline schedule, isolation, replay and causal checks without private data."""
import copy
import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np

import transfer83 as A


class Transfer83(unittest.TestCase):
    def test_budget_and_sources(self):
        plan = A.design83()
        self.assertEqual(json.loads(json.dumps(plan)),plan)
        self.assertEqual((plan["updates"],plan["jobs"]),(17280,184))
        seen = set()
        for label,parent,_ in A.stages():
            self.assertTrue(parent is None or parent in seen)
            self.assertNotIn(label,seen)
            seen.add(label)
        self.assertEqual(len(A.LOCKS),6)
        self.assertFalse(any(x.startswith(("weights","runs")) for x in plan["inputs"]))
        self.assertFalse(set(plan["inputs_actor"])&set(A.AUX))
        self.assertFalse(set(plan["inputs_actor"])&{"action","raw","ep","t","long_state"})

    def test_paired_exposures(self):
        roots = {name:{"6":list(range(6)),"48":list(range(48))} for name in A.TASKS}
        d = dict(task=np.repeat(np.arange(3),96),ep=np.tile(np.repeat(np.arange(48),2),3))
        ix = A.schedules(d,roots,A.SEEDS[0])
        self.assertEqual(sum(map(len,ix.values()))*8,A.design83()["updates"])
        for n in A.SHOTS:
            for target in ("fruit","buttons"):
                for mode in A.MODES:
                    selected = ix[f"{n}_{target}_{mode}"]
                    np.testing.assert_array_equal(selected,ix[f"{n}_{target}_Transfer"])
                    self.assertEqual(set(d["ep"][selected].ravel()),set(range(n)))
            rows = {}
            for mode in ("Replay","Joint"):
                arrays = [ix[f"{n}_{mode}_mid"],ix[f"{n}_{mode}"]]
                for counts,arr in zip(A.design83()["continual"][mode],arrays):
                    self.assertEqual(arr.shape,(90,24))
                    for t,count in enumerate(counts):
                        self.assertTrue(((d["task"][arr]==t).sum(1)==count).all())
                rows[mode] = np.sort(np.vstack(arrays).ravel())
            np.testing.assert_array_equal(rows["Replay"],rows["Joint"])
            np.testing.assert_array_equal(ix[f"{n}_Sequential"],ix[f"{n}_buttons_Transfer"])

    def test_block_only_scale(self):
        rng = np.random.default_rng(737)
        d = {k:rng.normal(size=(4,5,14)) for k in ("history","prev_action","state_seq","raw")}
        d.update(task=np.array([0,0,1,2]),future_state=np.zeros((4,14)))
        changed = copy.deepcopy(d)
        changed["raw"][2:] += .1
        with patch.object(A.T,"read",return_value={"state":{"mean":[0.]*14,"std":[1.]*14}}):
            first,norm = A.normalize(d)
            second,other = A.normalize(changed)
        for k in A.W.NORM:
            np.testing.assert_array_equal(norm[k],other[k])
        for k in ("history","prev_action","tracking","state_seq"):
            np.testing.assert_array_equal(first[k],second[k])
        self.assertFalse(np.array_equal(first["action"],second["action"]))

    def test_primary_family_and_pairing(self):
        self.assertEqual(A.paired(np.ones((2,12)))["p"],2/4096)
        with self.assertRaises(ValueError):
            A.paired(np.ones((1,24)))
        r = dict(episodes=list(range(12)),windows=20,skills={},**{k:[0.]*12 for k in A.X.METRICS})
        data = {f"{m}_{s}_{k}":{"scores":{task:r for task in A.TASKS}}
                for m in A.METHODS for s in A.SEEDS for k,_,_ in A.stages()}
        report = A.summarize(A.design83(),data)
        self.assertEqual(len(report["tests"]),88)
        self.assertTrue(all(t["holm"]==1 for t in report["tests"].values()))
        self.assertEqual(len(report["continual"]),24)
        json.dumps(report,allow_nan=False)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
    def test_gradients_reset_and_causal_mean(self):
        import torch
        torch.set_num_threads(2)
        b = dict(dino_seq=torch.randn(4,5,3,384),state_seq=torch.randn(4,5,14),
                 valid_seq=torch.ones(4,5,dtype=torch.bool),time_seq=torch.zeros(4,5),
                 task=torch.tensor([0,1,2,1]),future_dino=torch.randn(4,3,384),
                 future_state=torch.randn(4,14),long_dino=torch.randn(4,3,384),
                 long_valid=torch.tensor([True,False,True,False]))
        b.update({k:torch.randn(4,5,14) for k in ("history","prev_action","tracking","action")})
        for method in A.METHODS:
            src = A.initialize(method,123,None,False)
            scratch = A.initialize(method,245,None,False)
            reset = A.initialize(method,245,src.state_dict(),True)
            self.assertEqual(A.fingerprint(A.head(reset)),A.fingerprint(A.head(scratch)))
            self.assertNotEqual(A.fingerprint(A.head(reset)),A.fingerprint(A.head(src)))
            self.assertEqual(A.fingerprint(reset.encoder),A.fingerprint(src.encoder))
            x = {k:b[k] for k in A.X.OBS}
            before = src(**x)[0].detach()
            loss,parts = A.objective(src,method,b)
            self.assertEqual("forward" in parts,method in ("Latent","Split"))
            self.assertEqual("long_inverse" in parts,method=="Split")
            loss.backward()
            for mod in A.active(src,method).values():
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None),0)
            b["future_state"] *= -1
            b["long_dino"] *= -1
            self.assertTrue(torch.equal(before,src(**x)[0]))


if __name__=="__main__":
    unittest.main()
