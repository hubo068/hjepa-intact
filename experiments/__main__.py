"""Run from the checkout root. Never connects to a server."""
import io
from pathlib import Path
import re
import runpy
import sys
import tarfile
import unittest

from . import ROOT, activate, sources


def bundle(target, root=ROOT):
    """Create the historical flat upload layout without changing the checkout."""
    files = sources(root)
    docs = sorted(p for p in root.iterdir() if p.is_file() and
                  (p.suffix in {".md", ".pdf"} or p.name == "V04_release.svg"))
    with tarfile.open(target, "x:gz") as archive:
        for p in [*files.values(), *docs]:
            if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Not a project file: {p}")
            data = p.read_bytes()
            if p.suffix == ".md":
                # The remote docs and src directories are siblings.
                text = data.decode("utf-8")
                text = re.sub(r"\]\(experiments/[^)]+/([\w.-]+\.(?:py|sh|html))(?=[)#])",
                              r"](../src/\1", text)
                text = text.replace("](experiments/README.md", "](EXPERIMENTS.md")
                data = text.encode("utf-8")
            info = tarfile.TarInfo(p.name)
            info.size = len(data)
            info.mode = 0o755 if p.suffix == ".sh" else 0o644
            archive.addfile(info, io.BytesIO(data))
        index = root / "experiments" / "README.md"
        if index.is_file():
            if any(p.name.casefold() == "experiments.md" for p in docs):
                raise ValueError("EXPERIMENTS.md is reserved for the deployed index")
            text = re.sub(r"\]\(\.\./([\w.-]+\.md)\)", r"](\1)", index.read_text(encoding="utf-8"))
            text = re.sub(r"\[([^\]]+)\]\((?:v0\.[^)]*|shared/|\.\./v06/|\.\./deploy.ps1)\)", r"\1", text)
            data = text.encode("utf-8")
            info = tarfile.TarInfo("EXPERIMENTS.md")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
            docs.append(index)
    return len(files), len(docs)


def main(args):
    if not args or args[0] in ("-h", "--help"):
        print("python -m experiments {list [prefix] | script.py [args...] | test [modules...] | bundle output.tar.gz}")
        return
    op, *rest = args
    if op == "bundle" and len(rest) == 1:
        n, docs = bundle(Path(rest[0]))
        print(f"{n} source files, {docs} documents -> {rest[0]}")
        return
    files = activate()
    if op == "list":
        for name, p in files.items():
            if not rest or name.startswith(rest[0]):
                print(p.relative_to(ROOT).as_posix())
        return
    if op == "test":
        names = rest or [p.stem for n, p in files.items() if n.startswith("test_") and n.endswith(".py")]
        unittest.main(module=None, argv=["unittest", *names])
        return
    if op not in files or not op.endswith(".py"):
        raise SystemExit(f"Unknown script {op!r}. See python -m experiments list")
    path = files[op]
    sys.argv = [str(path), *rest]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
