"""Regression for the evidence manifest format and shuffled execution order."""
from pathlib import Path
import tempfile
import unittest
from review78 import digest, scoring_order, verify_summary


class TestReview(unittest.TestCase):
    def test_summary_names_are_stems(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            ev=dict(scores={},inputs={})
            for key in ("main","profiles","switch","rows","panel"):
                f=p/(key+".json")
                f.write_text(key,encoding="utf8")
                if key=="panel":
                    ev["inputs"][f.name]=digest(f)
                else:
                    ev["scores"][key]=digest(f)
            verify_summary(p,ev)
            (p/"rows.json").write_text("changed",encoding="utf8")
            with self.assertRaises(AssertionError):
                verify_summary(p,ev)

    def test_scoring_vs_execution(self):
        jobs=[dict(key="Split_722",panel="fresh0",policy="Split"),
              dict(key="Split_721",panel="fresh1",policy="Switch"),
              dict(key="Split_721",panel="fresh1",policy="Split"),
              dict(key="Split_721",panel="fresh0",policy="Switch")]
        self.assertEqual(scoring_order(jobs),jobs[::-1])
        self.assertEqual(jobs[0]["key"],"Split_722")
