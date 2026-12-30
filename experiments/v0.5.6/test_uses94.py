"""Reject silent pairing changes and distinguish applied and projected-away differences."""
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import numpy as np
from uses94 import evidence


class Realized(unittest.TestCase):
    def test_prefix(self):
        with TemporaryDirectory() as folder:
            tasks=[]
            for mode in ("Direct2","Copy2"):
                for seed in (3072,3073):
                    for panel in ("0","1"):
                        d=Path(folder)/f"{mode}_{seed}_{panel}"
                        d.mkdir()
                        z=np.zeros((10,2,5,14))
                        a=z.copy()
                        if mode=="Direct2":
                            a[:,1,4,0]+=.001
                        np.savez(d/"deployed.npz",views=z,robot=z,prev=z,goals=z,ids=z,skills=z,
                            sent=z,raw=a,affine=z)
                        np.savez(d/"decisions.npz",plan=a.reshape(10,1,2,70))
                        tasks.append(dict(policy=mode,training=seed,panel=panel,run=str(d),
                            weights=str(seed),anchor=panel,seeds=list(range(10*int(panel),10*int(panel)+10))))
            rows=evidence(tasks)
            self.assertEqual(len(rows),40)
            self.assertTrue(all(r["first_equal"] and r["second_plan"] and r["second_raw"]
                                and not r["second_sent"] and not r["second_fifth"] for r in rows))
            tasks[-1]["weights"]="wrong"
            with self.assertRaises(AssertionError):
                evidence(tasks)
