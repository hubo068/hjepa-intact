"""Synthetic only; no files or simulator state required."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from auditloss60 import attempt, audit, replay, summary
from loss60 import Loss60


def example():
    # Yellow. A firm lift, then three steps of complete separation at u23.
    arm = np.zeros((590,14))
    arm[:, 2] = -.157
    arm[:, 6] = 1.9014
    arm[272:, 6] = 1.90001
    block = np.zeros((590,10))
    block[:, 0], block[:, 2], block[:, 6] = .154, -.240, 1.
    block[240:272, 2] = -.177
    sensor = Loss60(0, 1)
    tr = [dict(q=q, meta=dict(active=[], checks=[]), obs=arm[q*5-1].tolist())
          for q in range(118)]
    tr[32]["meta"]["active"] = [dict(c=1, goal=[0.,0.,0.])]
    for u in range(33):
        q = 32+u
        z = 9. if 14 <= u < 16 else 63.
        jaw = 4.5 if u < 14 else tr[q]["obs"][6]
        out = sensor._update(u,z,jaw,.81,7.,3.,1.,.8,.8,True)
        tr[q]["meta"]["checks"].append(dict(c=1,u=u,trigger=False,**out))
    return attempt("synthetic",0,7,1,tr,arm,block)


class TestAuditLoss60(unittest.TestCase):
    def test_closed_slip(self):
        r = example()
        self.assertEqual(r["first_slip_step"], 275)
        self.assertTrue(r["closed_through_slip"])
        result = summary([r])
        self.assertEqual(result["tick_truth"]["slip"], 10)
        new = result["new"]["first_risk"]
        self.assertEqual(new["attempts"]["closed_slip_hit"], 1)
        self.assertEqual(new["slip_lag_from_physics"]["steps"], [5])
        self.assertEqual(result["old"]["first_risk"]["attempts"]["slip_miss"], 1)
        json.dumps(result, allow_nan=False)

    def test_dip_consumes_only_opportunity(self):
        r = example()
        r["frames"][3].update(truth="held",new="dip")
        new = summary([r])["new"]
        self.assertEqual(new["first_risk"]["attempts"]["slip_miss"], 1)
        self.assertEqual(new["first_risk"]["dip_report_without_dip"], 1)
        self.assertEqual(new["first_loss"]["attempts"]["slip_hit"], 1)

    def test_premature_unknown_and_advice(self):
        r = example()
        r["frames"][0].update(new="empty",truth="held")
        r["frames"][3].update(new="empty",truth="held")
        new = summary([r])["new"]
        self.assertEqual(new["pre_window_advice"]["held"], 1)
        self.assertEqual(new["first_risk"]["premature_confirmed_false"], 1)
        self.assertEqual(new["first_risk"]["false_loss"], 1)
        r["frames"][3]["truth"] = "unknown"
        new = summary([r])["new"]["first_risk"]
        self.assertEqual(new["loss_on_unknown"], 1)
        self.assertEqual(new["false_loss"], 0)

    def test_only_complete_nonoverlapping_panels(self):
        r = example()
        def fake(name, root):
            for i in range(10):
                for c in range(3):
                    yield dict(r, seed=int(name)*10+i, slot=i, c=c)
        with patch("auditloss60.batch", fake):
            out = audit(["0","1","2","3"], include_rows=True)
            self.assertEqual(out["decision_ticks"], 1200)
            self.assertEqual(len(out["rows"]), 120)
            with self.assertRaises(ValueError):
                audit(["0","1","2","02"])
        with self.assertRaises(ValueError):
            list(replay(0,[]))


if __name__ == "__main__":
    unittest.main()
