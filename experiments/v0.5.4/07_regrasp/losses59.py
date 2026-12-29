"""Mutually exclusive first unmet criteria. Descriptive, no changes to the primary endpoint."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys


def read(root, table, fields):
    with (root / (table + ".csv")).open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "fresh":
                for key in fields.split():
                    row[key] = {"True": True, "False": False}[row[key]]
                yield row


def stage(p):
    if not p["target"]:
        return "no_target"
    if p["attempted"] and not p["found"]:
        return "no_relocation"
    for key in ("lift", "carry", "stable", "released"):
        if not p[key]:
            return "no_" + key
    return "passed"


def causes(group):
    missing, recovered, misses = Counter(), Counter(), Counter()
    for p, o in group:
        result = stage(p)
        assert (result == "passed") == p["passed"]
        missing[result] += 1
        if p["attempted"]:
            recovered[result] += 1
        if o["missed_trigger"]:
            assert p["target"] and not p["attempted"]
            misses[o["truth"] + "_reported_" + o["label"]] += 1
    return dict(n=len(group), criteria=missing, after_trigger=recovered, missed=misses)


def run(root):
    def key(row):
        return row["run"], row["slot"], row["color"]

    pieces = list(read(root, "pieces", "target attempted found lift carry stable released passed"))
    obs = {key(o): o for o in read(root, "observer", "target trigger missed_trigger")}
    assert len(pieces) == len(obs) == len({key(p) for p in pieces}) == 1560
    pairs = [(p, obs[key(p)]) for p in pieces]
    for p, o in pairs:
        assert p["attempted"] == o["trigger"]
        assert all(p[k] == o[k] for k in ("target", "seed", "source", "sd"))
    data = {"main": causes(pairs)}
    for field in ("source", "color"):
        data[field] = {k: causes([(p, o) for p, o in pairs if p[field] == k])
                       for k in sorted({p[field] for p in pieces})}

    episodes = list(read(root, "episodes", "retried separation passed home"))
    assert len(episodes) == 520
    for trial in (True, False):
        runs = [r for r in episodes if r["retried"] == trial]
        data["retry" if trial else "no_retry"] = dict(
            n=len(runs), sep_runs=sum(r["separation"] for r in runs),
            sep_steps=sum(int(r["sep_steps"]) for r in runs),
            home=sum(r["home"] for r in runs), passed=sum(r["passed"] for r in runs))
    with (root / "losses.json").open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    print(data["main"], data["retry"], data["no_retry"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run(Path(sys.argv[1]))
