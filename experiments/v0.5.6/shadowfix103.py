"""Re-evaluate only the misordered diagnostic arguments in the immutable fit101 pilot."""
from unittest.mock import patch
import unittest
import numpy as np
import shadow100 as original

_values=original._values


def in_call_order(center,measured,last,raw,ref,sent,arm):
    # _one and _difference carry (raw,reference,projected). The old scalar
    # reporter alone accepted the first two arguments in reverse order.
    return _values(center,measured,last,ref=ref,raw=raw,cmd=sent,arm=arm)


def compare(previous,repaired):
    assert previous["sources"]==repaired["sources"] and previous["batches"]==repaired["batches"]
    by={}
    assert len(repaired["rows"])==len(previous["rows"])==480
    for a,b in zip(previous["rows"],repaired["rows"]):
        def one(x,y):
            assert x["raw_xy"]==y["ref_xy"] and x["ref_xy"]==y["raw_xy"]
            for k,v in x.items():
                if k not in ("raw_xy","ref_xy","projection","left","right"):
                    assert y[k]==v,k
        one(a,b)
        for side in ("left","right"):
            one(a[side],b[side])
        key=tuple(b[k] for k in ("q","training","seed","history"))
        assert by.setdefault(key,b["ref_xy"])==b["ref_xy"]
    assert len(by)==240
    assert original.summarize(repaired["rows"])==(repaired["tables"],repaired["captions"])


def rebuild(previous):
    with patch.object(original,"_values",in_call_order):
        repaired=original.collect()
    compare(previous,repaired)
    return repaired


class DiagnosticOrder(unittest.TestCase):
    def test_nonzero_residual_both_arms(self):
        ref,raw,sent=np.zeros((3,5,14))
        for i in (0,1):
            ref[4,7*i]=.011
            raw[4,7*i]=.021
            sent[4,7*i]=.024
            row=in_call_order(np.zeros(3),np.zeros(14),np.zeros(14),raw,ref,sent,i)
            self.assertAlmostEqual(row["ref_xy"],11)
            self.assertAlmostEqual(row["raw_xy"],21)
            self.assertAlmostEqual(row["projection"],3)
            self.assertAlmostEqual(row["xy"],24)
