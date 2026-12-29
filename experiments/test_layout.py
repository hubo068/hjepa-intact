"""Offline smoke tests for the local archive and deployment contract."""
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
import unittest

from . import ROOT, sources
from .__main__ import bundle, local_v04, report_path


class LayoutTests(unittest.TestCase):
    def test_versions(self):
        files = sources()
        for name, directory in (
            ("train.py", "shared"), ("audit.py", "v0.1"), ("features.py", "v0.2"),
            ("intact.py", "v0.3"), ("control45.py", "v0.4"), ("skillfit50.py", "v0.5"),
            ("study51.py", "v0.5.1"), ("train52.py", "v0.5.2"), ("study53.py", "v0.5.2"),
            ("verifier54.py", "v0.5.3"), ("viewer55.html", "v0.5.3"), ("view56.html", "v0.5.3"),
            ("interface57.py", "v0.5.4"), ("verify57.py", "v0.5.4"),
        ):
            with self.subTest(name=name):
                self.assertEqual(files[name].relative_to(ROOT).parts[:2], ("experiments", directory))

    def test_no_duplicate_basenames(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for version, name in [("v0.5", "run.py"), ("v0.5.1", "Run.py")]:
                path = root / "experiments" / version / name
                path.parent.mkdir(parents=True)
                path.touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                sources(root)

    def test_offline_bundle(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("experiments/v0.5.3/03_recovery/study56.py", "experiments/shared/env.sh",
                         "experiments/v0.5.3/03_recovery/view56.html", "experiments/__main__.py",
                         "results/local.py", "logs/test.sh", "experiments/v0.5.3/network.pt",
                         ".server_automation/server.psd1", "scratch57.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"example\n")
            (root / "README.md").write_text("[study](experiments/v0.5.3/03_recovery/study56.py)")
            target = root / "upload.tar.gz"
            self.assertEqual(bundle(target, root), (4, 1))
            with tarfile.open(target) as archive:
                self.assertCountEqual(archive.getnames(),
                                      ["env.sh", "study56.py", "view56.html", "scratch57.py", "README.md"])
                self.assertEqual(archive.extractfile("README.md").read(), b"[study](../src/study56.py)")
                self.assertEqual(archive.extractfile("study56.py").read(), b"example\n")

    def test_report_bundle(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = {
                "README.md": "[reports](reports/README.md)",
                "experiments/README.md": "[v](../reports/v0.5/V05.md#test)",
                "experiments/v0.5/model.py": "pass",
                "reports/README.md": "[v](v0.5/V05.md) [protocol](../v06/)",
                "reports/v0.5/V05.md": "[code](../../experiments/v0.5/model.py) [chart](../v0.4/V04.svg)",
                "reports/v0.4/V04.svg": "<svg/>",
                "reports/v0.5/V05.html": '<a href="../v0.4/V04.svg">chart</a>',
                "reports/v0.5/checkpoint.pt": "excluded",
                "reports/v0.5/private.csv": "excluded",
            }
            for name, value in data.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value, encoding="utf-8")
            target = root / "test.tar.gz"
            self.assertEqual(bundle(target, root), (1, 6))
            with tarfile.open(target) as archive:
                self.assertCountEqual(archive.getnames(), [
                    "model.py", "README.md", "REPORTS.md", "EXPERIMENTS.md", "V05.md",
                    "report_assets/V04.svg", "report_assets/V05.html",
                ])
                self.assertIn(b"(REPORTS.md)", archive.extractfile("README.md").read())
                self.assertIn(b"(V05.md#test)", archive.extractfile("EXPERIMENTS.md").read())
                self.assertIn(b"/tree/main/v06)", archive.extractfile("REPORTS.md").read())
                self.assertEqual(archive.extractfile("V05.md").read(), b"[code](../src/model.py) [chart](V04.svg)")
                self.assertIn(b'href="V04.svg"', archive.extractfile("report_assets/V05.html").read())
            (root / "reports/v0.4/v05.md").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous A10 docs"):
                bundle(root / "duplicate.tar.gz", root)

    def test_report_index(self):
        reports = ROOT / "reports"
        self.assertFalse([p for p in ROOT.glob("*.md") if p.name not in {"README.md", "AGENTS.md"}])
        index = (reports / "README.md").read_text(encoding="utf-8")
        for p in reports.rglob("*"):
            if p.is_file() and p.suffix in {".md", ".html", ".svg", ".pdf"} and p.parent != reports:
                self.assertIn("(" + p.relative_to(reports).as_posix() + ")", index)

    def test_legacy_report_links(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "reports/v0.4"
            folder.mkdir(parents=True)
            (folder / "V04.md").write_text("[clip](results/runs/a.mp4)")
            old = "[code](control45.py) [more](V04_generalization.md) [external](https://example.org/)"
            (folder / "V04_recovery.md").write_text(old)
            out = local_v04(root)
            self.assertEqual((out / "V04.md").read_text(), "[clip](../../results/runs/a.mp4)")
            fixed = (out / "V04_recovery.md").read_text()
            self.assertIn("(../../experiments/v0.4/04_recovery/control45.py)", fixed)
            self.assertIn("(../../reports/v0.4/V04_generalization.md)", fixed)
            self.assertIn("(https://example.org/)", fixed)
            self.assertEqual((folder / "V04_recovery.md").read_text(), old)

    def test_source_links(self):
        # Local run outputs are deliberately omitted from the public checkout.
        for doc in [*ROOT.glob("*.md"), *(ROOT / "experiments").rglob("README.md"),
                    *(ROOT / "reports").rglob("*.md"), *(ROOT / "reports").rglob("*.html")]:
            text = doc.read_text(encoding="utf-8")
            for link in re.findall(r'(?:\]\(|href="|src=")([^#)"\s]+)', text):
                if re.match(r"^[a-zA-Z][\w+.-]*:", link):
                    continue
                target = (ROOT / report_path(doc.relative_to(ROOT), link)).resolve()
                self.assertTrue(target.is_relative_to(ROOT), (doc, link))
                if not target.is_relative_to(ROOT / "results"):
                    self.assertTrue(target.exists(), (doc, link))


if __name__ == "__main__":
    unittest.main()
