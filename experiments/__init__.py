"""Local access to experiments that share the flat A10 module namespace."""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VERSION = re.compile(r"v\d+(?:\.\d+)+")
ASSETS = {".py", ".sh", ".html"}


def sources(root=ROOT):
    """Map each legacy src basename to one file, including root work in progress."""
    folder = root / "experiments"
    paths = [p for p in root.iterdir() if p.suffix in (".py", ".sh")]
    for group in sorted(folder.iterdir()):
        if group.name == "shared" or VERSION.fullmatch(group.name):
            paths.extend(p for p in group.rglob("*") if p.suffix in ASSETS)
    result = {}
    seen = {}
    for p in sorted(paths):
        if not p.is_file() or p.name.startswith(".") or "__pycache__" in p.parts:
            continue
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Not a project file: {p}")
        key = p.name.casefold()
        if key in seen:
            raise ValueError(f"Ambiguous A10 src filename: {seen[key]} and {p}")
        seen[key] = p
        result[p.name] = p
    return result


def activate():
    """Expose legacy absolute imports only in the calling Python process."""
    files = sources()
    dirs = sorted({str(p.parent) for p in files.values() if p.suffix == ".py"})
    sys.path[:0] = [p for p in dirs if p not in sys.path]
    return files


def load_tests(loader, tests, pattern):
    """Keep python -m unittest discover useful despite dotted version folders."""
    files = activate()
    for name, path in files.items():
        if path.parent != ROOT and path.suffix == ".py" and path.match(pattern or "test*.py"):
            tests.addTests(loader.loadTestsFromName(path.stem))
    return tests
