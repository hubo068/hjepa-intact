"""Bundle audited fresh outcomes and frozen predictions into one offline HTML file.

python -B src/viewer61.py runs/v054e_report runs/v054e_predictions.json
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ACTIONS = ("continue", "relift", "regrab", "view", "pose", "switch")
SEEDS = (6101, 6102, 6103)
MODELS = tuple(f"{g}_{s}" for g in ("obs","intact") for s in SEEDS)
METHODS = ("continue","regrab","view",*MODELS)
STATES = ("dip","empty","slip","held","unknown")


def require(ok, *context):
    if not ok:
        raise ValueError(" ".join(map(str,context)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def subset(record, keys):
    return {k:record[k] for k in keys}


def trim(result, key=None):
    out = subset(result, ("passed","count","home","min_mm","near","native"))
    out["pieces"] = [p["passed"] for p in result["pieces"]]
    require(len(out["pieces"]) == 3 and out["count"] == sum(out["pieces"])
            and out["passed"] == (out["home"] and out["count"] == 3), "Inconsistent score", key)
    if key is not None:
        out.update(subset(result, ("cost","first_pass","found","switched","sep_steps","aborted")))
        out["later"] = [[d["c"], d["action"]] for d in result["choices"][1:]]
        require(out["pieces"][result["c"]] == out["first_pass"] and
                all(c in range(3) and a in (1,3) for c,a in out["later"]), "Invalid decisions", key)
    return out


def pack(record, snapshot):
    seed, event = record["seed"], record["event"]
    require(type(seed) is int and record["split"] == "fresh", "Expected a fresh layout", seed)
    row = dict(seed=seed, original=trim(record["original"]), event=None)
    if event is None:
        require(snapshot is None and not record.get("branch"), "Unexpected decisions", seed)
        return row
    require(snapshot and snapshot["seed"] == seed and event["alarm"]
            and all(event[k] == snapshot[k] for k in ("q","c","label","ctrl_sha")),
            "Frozen snapshot mismatch", seed)
    require(event["c"] in range(3) and 23 <= event["q"]-4-28*event["c"] <= 32
            and event["label"] in STATES[:3] and event["truth"] in STATES, "Invalid alert", seed)
    row["event"] = subset(event, ("q","c","label","truth"))
    require(set(record["branch"]) == {*ACTIONS,"oldguard"}, "Expected seven outcomes", seed)
    row["branch"] = {k:trim(v,k) for k,v in record["branch"].items()}
    choices = snapshot["selected"]
    require(set(choices) == set(METHODS) and choices["continue"] == 0 and choices["regrab"] == 2
            and choices["view"] == (1 if event["label"] == "dip" else 3), "Fixed policies", seed)
    row["selected"] = choices
    row["zero"] = subset(snapshot["zero"], MODELS)
    row["pred"] = {}
    for m in MODELS:
        pred = snapshot["predictions"][m]
        require(all(len(pred[k]) == len(ACTIONS) and all(type(v) in (float,int) and math.isfinite(v)
                    for v in pred[k]) for k in ("prob","piece","cost","count","utility")),
                "Invalid predictions", seed, m)
        require(pred["action"] == choices[m] == max(range(len(ACTIONS)), key=pred["utility"].__getitem__)
                and row["zero"][m] in range(len(ACTIONS)), "Inconsistent decision", seed, m)
        row["pred"][m] = subset(pred, ("prob","piece","cost","count","utility"))
    return row


def bundle(root, frozen):
    summary = read(root/"summary.json")
    require(hashlib.sha256(frozen.read_bytes()).hexdigest() == summary["frozen"], "Wrong prediction file")
    decisions = read(frozen)["decisions"]
    layouts = read(root/"episodes.json")
    require(len(layouts) == len({r["seed"] for r in layouts}) == 100 and
            set(decisions) == {str(r["seed"]) for r in layouts}, "Expected 100 distinct frozen layouts")
    lookup = {r["seed"]:pack(r,decisions[str(r["seed"])]) for r in layouts}
    seen = set()
    totals = dict.fromkeys(METHODS, 0)
    with (root/"panel.csv").open(encoding="utf-8-sig",newline="") as f:
        for line in csv.DictReader(f):
            seed, m = int(line["seed"]), line["method"]
            require(seed in lookup and m in totals and (seed,m) not in seen, "Invalid panel row", seed,m)
            seen.add((seed,m))
            r = lookup[seed]
            if r["event"]:
                a = ACTIONS[r["selected"][m]]
                score = r["branch"][a]
            else:
                a, score = "shared", r["original"]
            require(line["action"] == a and all(str(score.get(k,"")) == line[k] for k in
                    ("passed","count","home","native","first_pass","near","cost"))
                    and float(line["min_mm"]) == score["min_mm"], "Panel mismatch", seed,m)
            totals[m] += int(score["passed"])
    primary = summary["primary"]
    require(len(seen) == 900 and primary["n"] == 100 and totals == primary["groups"]
            and sum(r["event"] is not None for r in lookup.values()) == summary["alerts"]["alerts"],
            "Panel totals disagree with summary")
    return dict(layouts=list(lookup.values()), actions=ACTIONS, seeds=SEEDS, primary=primary)


def generate(root, frozen):
    root = Path(root)
    data = bundle(root, Path(frozen))
    template = Path(__file__).with_name("view61.html").read_text(encoding="utf-8")
    marker = "/*DATA*/{}"
    require(template.count(marker) == 1, "Invalid template")
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",",":"))
    dest = root/"paired.html"
    with dest.open("x", encoding="utf-8") as f:
        f.write(template.replace(marker, payload.replace("<", "\\u003c")))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(generate(args.report_dir, args.predictions))
