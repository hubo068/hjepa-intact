"""Regression checks for the evidence-only modules. No trial is started."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from trace87 import rising
from publish88 import plot,counts85,C
from review88 import ALL,NEW,EXTRA,POOLED


class Receipt(unittest.TestCase):
    def test_registered_handoff(self):
        self.assertEqual(ALL,["v056_anchor81","v056_confirm82","v056_motion84",
                              "v056_control85","v056_transfer83","v06_hjepa86",
                              "v056_anchor89","v056_expand89"])
        self.assertEqual(NEW+EXTRA,POOLED)
        self.assertEqual(len(set(POOLED)),70)
        self.assertEqual((len(NEW),len(EXTRA)),(20,50))

    def test_preclosed_is_not_a_new_grasp(self):
        q=np.array([4.5,1.9,1.9,4.2,3.2,2.,4.5,2.])
        self.assertIsNone(rising(q,2,5))
        self.assertEqual(rising(q,2,8),5)
        self.assertEqual(rising(q,1,8),1)

    def test_empty_is_a_measured_failure(self):
        pieces={c:dict(event=False,passed=True,empty=True,slip=False) for c in C}
        x=dict(pieces=pieces,home=True,passed=True,event=False,bridge=False,native=True)
        table=counts85(["G"],{"G":[x]*10})
        self.assertIn("| G | 0 | 0 | 10 | 10 | 10 | 0/0/0 | 30 | 0 |",table)
        with self.assertRaises(AssertionError):
            counts85(["G"],{"G":[x]*9})

    def test_no_clipped_chart(self):
        f={k:dict(delta=.03,ci=[-.04,.1]) for k in ("Fwd-BC","Fwd-I00")}
        data=dict(tests=f,descriptive=dict(event=f))
        with tempfile.TemporaryDirectory() as d:
            plot(data,Path(d))
            self.assertIn("+3.0", (Path(d)/"V056_pairs.svg").read_text(encoding="utf8"))
            f["Fwd-BC"]["ci"][1]=.6
            with self.assertRaises(AssertionError):
                plot(data,Path(d))
