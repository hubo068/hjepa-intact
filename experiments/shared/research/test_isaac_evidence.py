"""Metadata-only tests; no simulation, GPUs or blind data needed."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import isaac_evidence as audit


class EvidenceTests(unittest.TestCase):
    def test_overlapping_or_repeated_roots_blocked(self):
        sizes = {"train": 2, "dev": 1}
        self.assertEqual(audit.partition({"train": [1, 2], "dev": [3]}, sizes), sizes)
        for roots in ([1, 1], [1, 3], [True, 2], [1], [1, 4, 2]):
            with self.assertRaises(ValueError):
                audit.partition({"train": roots, "dev": [3]}, sizes)

    def test_weight_version_drift(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"checkpoint.pt"
            path.write_bytes(b"fixture: original")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(audit.verified(path, digest), digest)
            path.write_bytes(b"fixture: changed")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                audit.verified(path, digest)

    def test_losses_and_training_budget(self):
        terms = dict(action=1., smooth=1., forward=.1, next=.1, far=.1, loss=2.)
        log = [dict(step=t, **terms) for t in [1, *range(100, 901, 100)]]
        audit.check_log("Blind", log)
        with self.assertRaises(ValueError):
            audit.check_log("Split", log)
        with self.assertRaises(ValueError):
            audit.check_log("Blind", log[:-1])
        log[-1]["loss"] = float("nan")
        with self.assertRaises(ValueError):
            audit.check_log("Blind", log)

    def test_inactive_auxiliary_is_not_evidence(self):
        g = dict(actor=2., action_encoder=3., vision_projection=4., fusion=.2, intent=1.,
                 phase=.01, forward=1., inverse=1., objects=.01, progress_estimator=0.)
        audit.check_gradients("Split", g)
        with self.assertRaises(ValueError):
            audit.check_gradients("Split", dict(g, actor=0))
        with self.assertRaises(ValueError):
            audit.check_gradients("Split", dict(g, forward=0))
        with self.assertRaises(ValueError):
            audit.check_gradients("Blind", g)
        with self.assertRaises(ValueError):
            audit.check_gradients("Split", dict(g, actor=float("nan")))


if __name__ == "__main__":
    unittest.main()
