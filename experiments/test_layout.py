"""Offline smoke tests for the local archive and deployment contract."""
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
import unittest

from . import ROOT, sources
from .__main__ import bundle


class LayoutTests(unittest.TestCase):
    def test_versions(self):
        files = sources()
        for name, directory in (
            ("train.py", "shared"), ("audit.py", "v0.1"), ("features.py", "v0.2"),
            ("intact.py", "v0.3"), ("control45.py", "v0.4"), ("skillfit50.py", "v0.5"),
            ("study51.py", "v0.5.1"), ("train52.py", "v0.5.2"), ("study53.py", "v0.5.2"),
            ("verifier54.py", "v0.5.3"), ("viewer55.html", "v0.5.3"), ("view56.html", "v0.5.3"),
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

    def test_source_links(self):
        recovery = ROOT / "experiments/v0.4/04_recovery/README.md"
        for doc in [*ROOT.glob("*.md"), ROOT / "V06.html", ROOT / "experiments" / "README.md", recovery]:
            links = re.findall(r'(?:\]\(|href="|src=")([^)#"]+)', doc.read_text(encoding="utf-8"))
            for link in links:
                if link.startswith(("https:", "http:", "results/")):
                    continue
                if doc.name == "V04_recovery.md" and re.fullmatch(r"\w+45\.py", link):
                    self.assertIn(f"]({link})", recovery.read_text(encoding="utf-8"))
                    self.assertTrue((recovery.parent / link).is_file(), link)
                    continue
                if link.endswith((".py", ".sh", ".ps1")) or link.startswith("experiments/"):
                    self.assertTrue((doc.parent / link).exists(), (str(doc), link))


if __name__ == "__main__":
    unittest.main()
