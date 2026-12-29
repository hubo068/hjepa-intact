"""Generate an offline paired viewer from one complete six-method evaluation.

python -B src/viewer60.py <report_dir>
"""
import argparse
import csv
import json
from pathlib import Path

METHODS = ("off", "old", "fixed", "guard", "obs", "intact")
OUTCOMES = ("passed", "strict", "native", "home")
COLORS = ("red", "yellow", "green")
ACTIONS = ("-", "continue", "relift", "regrab")


def panel(rows):
    result = {}
    for line, row in enumerate(rows, 2):
        seed, method = str(int(row["seed"])), row["method"]
        group = result.setdefault(seed, {})
        if method not in METHODS or method in group:
            raise ValueError(f"Line {line}: unknown or duplicate method {method!r} for {seed}")
        trial = {}
        for name in OUTCOMES + COLORS:
            if row[name] not in ("True", "False"):
                raise ValueError(f"Line {line}: invalid boolean for {name}")
            trial[name] = row[name] == "True"
        for name in ("sep_steps", "aborts"):
            trial[name] = int(row[name])
            if trial[name] < 0:
                raise ValueError(f"Line {line}: negative {name}")
        trial["actions"] = [row[f"{c}_action"] for c in COLORS]
        if any(v not in ACTIONS for v in trial["actions"]):
            raise ValueError(f"Line {line}: unrecognized recovery decision")
        group[method] = trial
    if len(result) != 40:
        raise ValueError(f"Expected 40 distinct layouts, found {len(result)}")
    for seed, group in result.items():
        missing = set(METHODS) - group.keys()
        if missing:
            raise ValueError(f"{seed}: missing methods {sorted(missing)}")
    return result


def render(rows):
    template = Path(__file__).with_name("view60.html").read_text(encoding="utf-8")
    marker = "/*DATA*/{}"
    if template.count(marker) != 1:
        raise ValueError("Expected one data placeholder in view60.html")
    data = json.dumps(panel(rows), ensure_ascii=True, separators=(",", ":"))
    return template.replace(marker, data.replace("<", "\\u003c"))


def generate(root):
    root = Path(root)
    with (root / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        page = render(csv.DictReader(f))
    dest = root / "paired.html"
    with dest.open("x", encoding="utf-8") as f:
        f.write(page)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    print(generate(parser.parse_args().report_dir))
