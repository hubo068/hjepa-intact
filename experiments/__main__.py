"""Run from the checkout root. Never connects to a server."""
import io
import posixpath
from pathlib import Path
import re
import runpy
import sys
import tarfile
import unittest
from urllib.parse import quote, unquote

from . import ROOT, VERSION, activate, sources


LEGACY = ("V04.md", "V04_recovery.md")


def report_path(doc, url):
    """Resolve links in the two unchanged V0.4 originals and in newer reports."""
    if doc.parent.as_posix() == "reports/v0.4" and doc.name in LEGACY:
        if url.startswith("results/"):
            return posixpath.normpath(url)
        if re.fullmatch(r"\w+45\.py", url):
            return "experiments/v0.4/04_recovery/" + url
    return posixpath.normpath(posixpath.join(doc.parent.as_posix(), unquote(url)))


def local_v04(root=ROOT):
    """Generate clickable local copies without rewriting the two archived originals."""
    out = root / "tmp" / "v04-links"
    out.mkdir(parents=True, exist_ok=True)
    for name in LEGACY:
        doc = Path("reports/v0.4") / name
        text = (root / doc).read_text(encoding="utf-8")
        text = re.sub(r'\]\((?![a-zA-Z][\w+.-]*:|/)([^#)\s]+)',
                      lambda m: "](../../" + report_path(doc, m[1]), text)
        (out / name).write_text(text, encoding="utf-8")
    return out


def documents(root):
    """Resolve local report names to their original flat A10 docs/ names."""
    entries = {p: p.name for p in root.iterdir() if p.suffix in {".md", ".pdf"}}
    for folder, name in (("experiments", "EXPERIMENTS.md"), ("reports", "REPORTS.md")):
        index = root / folder / "README.md"
        if index.is_file():
            entries[index] = name
    for version in sorted((root / "reports").glob("*")):
        if version.name != "reference" and not VERSION.fullmatch(version.name):
            continue
        for p in sorted(version.rglob("*")):
            if any(part.startswith(".") for part in p.relative_to(version).parts):
                continue
            if p.is_file() and p.suffix in {".md", ".pdf", ".svg", ".html", ".png", ".jpg", ".webp"}:
                entries[p] = p.name
    seen = set()
    for p, name in entries.items():
        if name.casefold() in seen:
            raise ValueError(f"Ambiguous A10 docs filename: {name}")
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Not a project file: {p}")
        seen.add(name.casefold())
    return entries


def deployed_text(text, doc, targets):
    """Rebase links in the copy only. Keep fragments and external URLs intact."""
    def replace(match):
        lead, url = match.groups()
        if re.match(r"[a-zA-Z][\w+.-]*:|/", url):
            return match[0]
        path = report_path(doc, url)
        target = targets.get(path)
        if path.startswith("results/"):
            target = "../" + path[len("results/"):]
        elif target is None and (path in {"experiments", "v06", "deploy.ps1", "fetch.ps1", "status.ps1"}
                                 or path.startswith(("experiments/", "v06/", ".agents/"))):
            kind = "tree" if url.endswith("/") else "blob"
            target = f"https://github.com/hubo068/hjepa-intact/{kind}/main/{quote(path)}"
        return lead + target if target else match[0]

    return re.sub(r'(\]\(|href="|src=")([^#)"\s]+)', replace, text)


def bundle(target, root=ROOT):
    """Create an upload archive without changing the checkout or mixing report HTML into src."""
    files = sources(root)
    docs = documents(root)
    targets = {p.relative_to(root).as_posix(): "../src/" + name for name, p in files.items()}
    targets.update({p.relative_to(root).as_posix(): name for p, name in docs.items()})
    with tarfile.open(target, "x:gz") as archive:
        for p in [*files.values(), *docs]:
            name = docs.get(p, p.name)
            data = p.read_bytes()
            if p in docs:
                if p.suffix in {".md", ".html"}:
                    data = deployed_text(data.decode("utf-8"), p.relative_to(root), targets).encode("utf-8")
                if p.suffix not in {".md", ".pdf"}:
                    name = "report_assets/" + name
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755 if p.suffix == ".sh" else 0o644
            archive.addfile(info, io.BytesIO(data))
    return len(files), len(docs)


def main(args):
    if not args or args[0] in ("-h", "--help"):
        print("python -m experiments {list [prefix] | script.py [args...] | test [modules...] | bundle output.tar.gz | v04-links}")
        return
    op, *rest = args
    if op == "v04-links" and not rest:
        print(local_v04())
        return
    if op == "bundle" and len(rest) == 1:
        n, docs = bundle(Path(rest[0]))
        print(f"{n} source files, {docs} documents -> {rest[0]}")
        return
    files = activate()
    if op == "research":
        from science_entry import main as research
        return research(rest)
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
