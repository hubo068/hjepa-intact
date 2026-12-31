"""Layout-level statistics and local tamper-detection tests."""
from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np
from hl_review import check_prefix, digest, paired, rate


class StatisticalTests(unittest.TestCase):
    def test_ties(self):
        result = paired([0]*20)
        self.assertEqual(result["p"],1.)
        self.assertEqual(result["ci"],[0.,0.])
        self.assertEqual(result["delta"],0.)

    def test_one_loss(self):
        result = paired([1]*5+[-1]+[0]*14)
        self.assertEqual(result["p"],14/64)
        self.assertEqual(result["delta"],.2)
        self.assertEqual(result["losses"],1)
        self.assertEqual(result["gains"],5)

    def test_rate(self):
        self.assertAlmostEqual(rate(20,20)[0],.838875,places=5)
        self.assertAlmostEqual(rate(0,20)[1],.161125,places=5)


class PrefixTests(unittest.TestCase):
    def test_digest_and_final_warmup_step(self):
        source = BytesIO()
        warm = np.zeros((20,10,14))
        np.savez(source, commands=warm)
        raw = source.getvalue()
        arrays = {"commands":np.zeros((590,10,14))}
        with ZipFile(BytesIO(), "w") as z:
            z.writestr("attempts/evaluate/1/out/dev_cap/state.npz", raw)
            def verify(h):
                check_prefix(z,"dev_cap",{"state.npz":h},[("state.npz",arrays)])
            arrays["commands"][20,9,13] = 1
            verify(digest(raw))
            with self.assertRaises(AssertionError):
                verify("0"*64)
            arrays["commands"][19,9,13] = 1
            with self.assertRaises(AssertionError):
                verify(digest(raw))
