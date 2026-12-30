"""Read-only replay tests. The full private archive test skips in public clones."""
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replay055 as R


class ReplayChecks(unittest.TestCase):
    def test_missing_duplicate_or_wrong_shard_fails_before_scoring(self):
        original = b'{"rows":[]}'
        manifest = json.dumps({"a.json": R._sha(original)}).encode()
        with TemporaryDirectory() as t, patch.dict(R.MANIFESTS, pilot=R._sha(manifest)):
            path = Path(t)/"s.tar.gz"

            def load(items):
                with tarfile.open(path, "w:gz") as tar:
                    for name, body in [("inputs.json", manifest), *items]:
                        entry = tarfile.TarInfo(name)
                        entry.size = len(body)
                        tar.addfile(entry, BytesIO(body))
                return R._archive(path, "pilot", [dict(run="a")])

            sample = [("a.json", original)]
            for msg, items in (("missing shard", []), ("duplicate shard", 2*sample),
                               ("fingerprint", [("a.json", b"{}")]), ("extra shard", [("../a", b"x")])):
                with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                    load(items)
            self.assertEqual(load(sample), {"a.json": {"rows": []}})
            self.assertFalse((Path(t)/"a.json").exists())

    def test_missed_grasp_is_an_observation(self):
        p = dict(target=True, stable=False, released=True, passed=False, pickup=False,
                 transport=False, evidence=False, bridge=False, intervals=[], event=False, empty=True)
        row = dict(home=True, bridge=False, strict=False, passed=False, native=False, event=False,
                   same_hand_overlap=False, targets=[True]*3, task_edits=0, total=7980, edits=0,
                   edit_axes=[0]*14, pieces={c: p.copy() for c in R.COLORS})
        R._check_episode(row, "empty")
        row["bridge"] = True
        with self.assertRaisesRegex(ValueError, "episode evidence"):
            R._check_episode(row, "forged")

    def test_wrong_weight_plan_is_never_repaired_as_a_summary(self):
        with TemporaryDirectory() as t:
            path = Path(t)/"screen.json"
            path.write_bytes(b'{"weights":"changed"}')
            with self.assertRaisesRegex(ValueError, "weight identity"):
                R._frozen(path, R._sha(b'{"weights":"frozen"}'))

    def test_merge_recovery_does_not_overwrite_broken_input(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            path = root/R.REPORT/"stats.json"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"{broken")
            repairs = []
            original = dict(n=5, positives=0)
            self.assertEqual(R._derived(root, "stats", original, lambda x:x, repairs), original)
            self.assertEqual(len(repairs), 1)
            self.assertEqual(repairs[0]["source_sha256"], R._sha(path.read_bytes()))
            self.assertEqual(path.read_bytes(), b"{broken")

    def test_full_archive_when_available(self):
        root = Path.cwd()
        if not (root/"results/logs/v055g_screen.json").is_file():
            self.skipTest("Requires the local project mirror of the 120 V0.5.5 score shards")
        with TemporaryDirectory() as t:
            out = Path(t)/"audit"
            result = R.replay(root, out)
            self.assertEqual(result["episodes"], dict(pilot=120, main=960, clean=40, timing=80))
            self.assertEqual(result["repairs"], [])
            self.assertEqual(result["layouts"], 40)
            self.assertEqual(result["counts"]["Split"]["bridge"], 106)
            self.assertEqual(result["checks"]["policy_failures"]["main"], 375)
            self.assertEqual(result["timing"], dict(Clock=25, Observe=14, Filter=22))
            self.assertEqual(len(result["tests"]), 8)
            self.assertAlmostEqual(min(v["holm"] for v in result["tests"].values()), .2203369140625)
            for k, n in R.TOTALS.items():
                config = R._load((out/(k+".json")).read_bytes())["experiment"]
                self.assertEqual(len(config["expected_ids"]), n)
                self.assertTrue((out/config["shards"]).is_file())


if __name__ == "__main__":
    unittest.main()
