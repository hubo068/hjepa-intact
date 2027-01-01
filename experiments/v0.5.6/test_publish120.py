"""Local delivery checks independent of any trained weights, dataset or simulation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import review120


class ConditioningRelease(TestCase):
    def test_gate_retains_content_config(self):
        with TemporaryDirectory() as tmp, mock.patch.object(review120, "result", return_value={}), \
                mock.patch.object(review120, "summary", return_value=("F-table", "I-table")):
            d = Path(tmp)
            report = d / "report.md"
            report.write_text("F-table\nI-table\n", encoding="utf8")
            items = []
            review120.validate(d, items, report)
            (name, kind, config), = items
            self.assertEqual((name, kind), ("conditioning", "content"))
            expected = review120.load(config)
            self.assertNotEqual(config, d / "checks.json")
            self.assertIn("1,130", expected["text"]["required"])
            self.assertEqual(expected["text"]["file"], report.name)
            review120.save(d / "checks.json", {"checks": [{"id": name, "config": config.name}]})
            self.assertEqual(review120.load(config), expected)
            for bad in ("F-table\n", "F-table\nI-table\nI-table\n"):
                report.write_text(bad, encoding="utf8")
                with self.assertRaises(AssertionError):
                    review120.validate(d, [], report)
