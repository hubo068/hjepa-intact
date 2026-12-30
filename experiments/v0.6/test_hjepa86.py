"""Synthetic causal, grading, pairing and gradient checks. No remote inputs."""
import importlib.util
import unittest
import numpy as np
import hjepa86 as m


class Dispatch86(unittest.TestCase):
    def test_panel_isolation(self):
        split = m.panel_split()
        self.assertEqual(list(map(len,split.values())), [3,1,1])
        ids = {i for panels in split.values() for p in panels for i in m.roots(p)}
        self.assertEqual(len(ids),50)
        jobs = []
        for p in range(5):
            for t in m.REPEATS:
                for a in m.METHODS:
                    jobs.append(dict(panel=f"fresh{p}", training=t,policy=a,seeds=m.roots(p),
                        run=f"v055i_screen_{a}_{t}_fresh{p}",anchor=f"v055i_seed{p}_capture",
                        task="sort_blocks",recovery=False,state_sha=str(p),tx_sha=str(p),
                        fork_sha=str(p),weights=("Split" if a == "Switch" else a)+str(t)))
        self.assertEqual(len(m.schedule86(jobs)),200)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            m.schedule86(jobs[:-1]+[jobs[0]])
        with self.assertRaisesRegex(ValueError,"physical anchor"):
            m.schedule86(jobs[:-1]+[dict(jobs[-1],fork_sha="corrupt")])
        with self.assertRaisesRegex(ValueError,"weights"):
            m.schedule86(jobs[:-1]+[dict(jobs[-1],weights="wrong")])

    def test_dispatch_cut(self):
        buf = {k:np.zeros((2,7)+v) for k,v in dict(robot=(5,28),prev=(5,14),
            views=(3,384),goals=(2,4),ids=(2,),raw=(5,14),sent=(5,14)).items()}
        z = m.policy_input(buf)
        self.assertEqual(z["context"].shape,(2,215))
        for a in buf.values():
            a[:,1:] = np.nan
        buf["sent"][:] = np.nan
        buf["training"] = "invalid"
        for k,v in m.policy_input(buf).items():
            np.testing.assert_array_equal(v,z[k])
        buf["raw"][:,0,4,13] = 1.
        self.assertEqual(m.policy_input(buf)["action"][0,-1],1.)
        buf["goals"][:,0,0] = 1.
        with self.assertRaisesRegex(ValueError,"red instruction"):
            m.policy_input(buf)

    def test_success_requires_motion_and_release(self):
        n = 4
        hand = np.zeros((n,590,7))
        hand[...,0] = -.154
        hand[...,2] = .02
        hand[...,6] = 4.5
        obj = np.zeros((n,590,13))
        obj[...,6] = 1.
        paper = obj.copy()
        paper[...,0] = .1
        rows = [dict(pieces=dict(red=dict(empty=False,slip=False)),bridge=True)]*n
        obj[:,50:110,2] = .04
        obj[:,50:110,0] = np.linspace(0,.1,60)
        obj[:,110:,0] = .1
        hand[:,50:110,0] += obj[:,50:110,0]
        hand[:,50:110,2] += .04
        hand[:,50:110,6] = 2.
        hand[1,:,6] = 4.5           # moved without a grasp
        hand[2,289,6] = 2.          # held closed at red stop
        obj[3,290:,0] = 3.          # disturbance after red stop
        v = m.targets(hand,obj,paper,rows)
        self.assertEqual(v["labels"][:,0].tolist(),[True,False,False,True])
        self.assertEqual(v["subgoals"].shape,(4,4,4))
        self.assertEqual(v["links"].shape,(4,4,6))

    def test_root_paired(self):
        a = np.ones((10,5))
        b = np.zeros_like(a)
        r = m.paired(a,b)
        self.assertEqual(r["p"],2/1024)
        self.assertEqual(r["wins"],50)
        self.assertEqual(m.paired(a,a)["p"],1.)
        records = dict.fromkeys(m.CONTROLS,b)
        records.update(HJ=a)
        self.assertEqual(m.contrasts(records)["HJ-H0"]["holm"],8/1024)
        scores = np.arange(80).reshape(2,5,8)
        ix = m.best(scores,np.ones_like(scores,dtype=float))
        np.testing.assert_array_equal(m.chosen(scores,ix),scores[...,7])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch required for packed model test")
    def test_forward_gradient_and_ablation(self):
        import torch
        torch.set_num_threads(2)
        rng = np.random.default_rng(79)
        shape = (10,5,8)
        ds = {k:rng.normal(size=shape+v).astype(np.float32) for k,v in
              dict(action=(70,),context=(215,),z0=(96,),future=(4,96),labels=(3,),
                   cost=(1,),subgoals=(4,4),links=(4,6),initial=(6,)).items()}
        for k in ("context","z0"):
            ds[k][:] = ds[k][:,:1,:1].copy()
        ds["labels"] = (ds["labels"] > 0).astype(np.float32)
        norm = m.normalize(ds)
        train = m.scaled(ds,norm)
        models = {}
        for mode in m.FITS:
            models[mode],trace = m.train86(train,mode,steps=2)
            self.assertGreater(trace["gradient"]["adapter"],0.)
            self.assertGreater(trace["gradient"]["predict"],0.)
            self.assertEqual(trace["gradient"]["relation"] == 0., mode == "H0")
        p = m.forward(models["HJ"],train,"HJ")
        q = m.forward(models["HJ"],train,"Permute")
        torch.testing.assert_close(q["scores"],p["scores"].roll(1,dims=2))
        result,ledger = m.evaluate86(models,norm,ds,"dev")
        m.audit_ledger(ledger,result)
        self.assertEqual(result["n_slates"],50)
        self.assertEqual(result["methods"]["NoAction"]["red"],result["methods"]["Copy"]["red"])
        ledger["outputs"]["HJ"]["index"][0][0] = -1
        with self.assertRaisesRegex(ValueError,"decision mismatch"):
            m.audit_ledger(ledger,result)


if __name__ == "__main__":
    unittest.main()
