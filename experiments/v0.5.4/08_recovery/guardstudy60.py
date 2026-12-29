"""CPU command replay of V054c, with its measured history and requests frozen.

python -B src/guardstudy60.py
This is a diagnostic of project() limits only. New grasp outcomes or later
sensor inputs cannot be inferred, since this does not run the physics loop.
"""
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from guard60 import Guard60
from pick51 import project


def read(name):
    with (Path("runs/v054c_report") / (name + ".csv")).open() as stream:
        return [r for r in csv.DictReader(stream) if r["split"] == "fresh"]


def study():
    pieces = {(p["run"], int(p["slot"]), c): p for p in read("pieces")
              for c in ["red yellow green".split().index(p["color"])]}
    batches = defaultdict(list)
    counts = Counter()
    for episode in read("episodes"):
        if episode["retried"] == "True":
            batches[episode["run"]].append(episode)
        else:
            counts["unchanged_no_retry"] += 1
    for name, episodes in batches.items():
        d = Path("runs", name)
        home = json.loads((d / "config.json").read_text())["home"]
        with np.load(d / "state.npz") as data:
            sent, request = data["commands"], data["request"]
        traces = defaultdict(list)
        with (d / "trace.jsonl").open() as stream:
            for r in map(json.loads, stream):
                if r["meta"]["retries"]:
                    traces[r["i"]].append(r)
        for e in episodes:
            i = int(e["slot"])
            guard = Guard60(home[i])
            before = int(e["sep_steps"])
            # Count any original limits outside a retry without modification.
            after = before
            last = None
            altered = False
            stop = -1
            for r in traces[i]:
                q, meta = r["q"], r["meta"]
                t = 5*q
                if stop != t:
                    last = sent[t-1, i]
                p = request[t:t+5, i]
                out, note = guard.apply(q, last, p, r["obs"], meta)
                assert note["changed"] == (not np.array_equal(out, p))
                if note["changed"]:
                    altered = True
                    counts[note["mode"] + "_packets"] += 1
                    sl = slice(0, 7) if note["arm"] == 1 else slice(7, 14)
                    assert np.array_equal(out[:, sl], p[:, sl])
                stop = t+5
                if note["changed"] or not np.array_equal(last, sent[t-1, i]):
                    issued, flags = project(last, out)
                    last = issued[-1]
                    after += (sum("separation" in v for v in flags)
                              - sum("separation" in v for v in r["safe"]))
                else:
                    last = sent[t+4, i]
            counts["retry"] += 1
            counts["altered"] += int(altered)
            counts["sep_before"] += int(before > 0)
            counts["sep_after"] += int(after > 0)
            counts["steps_before"] += before
            counts["steps_after"] += after
            counts["new_limit"] += int(after > 0 and not before)
            counts["aborted"] += len(guard.aborted)
            for c in guard.aborted:
                p = pieces[name, i, c]
                counts["aborted_" + p["color"]] += 1
                counts["aborted_old_passed"] += int(p["passed"] == "True")
                counts["aborted_no_previous_limit"] += int(before == 0)
            if after:
                print(name, i, e["seed"], before, after)
    if (counts["retry"],counts["steps_before"]) != (126,4570):
        raise ValueError("unexpected V054c panel")
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
