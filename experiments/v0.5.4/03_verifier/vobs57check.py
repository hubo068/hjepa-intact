"""Read back the frozen decisions and verify metric/branch accounting on CPU."""
from pathlib import Path
import csv
import json

import numpy as np

import vobs57 as V
import vobs57eval as E
from vobs57fit import sha, write, table


def main():
    report = V.load(V.OUT / "summary.json")
    lock = V.load(E.LOCK)
    E.check_hashes(lock["hashes"])
    assert lock["frozen"] < report["started"]
    assert report["locked_sha"] == sha(E.LOCK) and report["input_sha"] == sha(E.TEST)
    net = V.Frozen()
    tests = [json.loads(row) for row in E.TEST.open()]
    assert len(tests) == len({(r["seed"], r["A"]) for r in tests}) == 240
    with (V.OUT / "decisions.csv").open() as f:
        decisions = list(csv.DictReader(f))
    assert len(decisions) == 240 * len(E.LEVELS) * len(E.METHODS)
    controls = {g: [] for g in E.METHODS}
    cal = lock["calibration"]
    current_rows = []
    shared_rows = []
    for group in E.METHODS:
        predictions = []
        for t in tests:
            f = t["first"]["frames"]
            p = E.decision(net, f, group, cal)
            predictions.append(p)
        samples = tests[0]["first"]["frames"]
        if group in ("Single", "Causal5", "Pool5"):
            cutoff = 1 if group == "Single" else 5
            sub = E.decision(net, samples[-cutoff:], group, cal)
            assert sub == predictions[0]
        if group in ("Single", "Pool5", "Causal5", "Events", "Vobs"):
            shifted = np.array(samples)
            shifted[:, 27:] += [40., -31.]
            np.testing.assert_allclose(E.decision(net, shifted, group, cal)["p"],
                                       predictions[0]["p"], atol=5e-6)
        idx = np.argsort([-p["confidence"] for p in predictions], kind="stable")[:216]
        for level in E.LEVELS:
            pair = [r for r in decisions if r["group"] == group and r["level"] == level]
            assert len(pair) == len(tests)
            totals = []
            for i, (record, d, p) in enumerate(zip(tests, pair, predictions)):
                f = record["first"]
                assert int(d["seed"]) == record["seed"] and int(d["A"]) == record["A"]
                assert (d["ok"] == "True") == f["ok"] and (d["pred"] == "True") == p["hold"]
                assert d["truth"] == f["truth"] and d["state"] == p["state"]
                np.testing.assert_allclose(float(d["p"]), p["p"], atol=1.e-7)
                # Review dispatches the complete observer including that
                # observer's frozen abstention threshold. Also audit the
                # pre-recorded joint threshold separately, without refitting.
                dispatched = (("Vobs" if f["frames"][-1][0] <= V.LOW_MM else "Old")
                              if group == "Review" else group)
                known = (level == "all" or (level == "top90" and i in idx) or
                         (level == "locked" and p["confidence"] >= cal[dispatched]["cut"]))
                assert (d["known"] == "True") == known
                votes = [v for v in record["votes"]["INTACT"] if v["sd"] == 601]
                assert len(votes) == 1
                pick = max(E.MOVES, key=lambda a: votes[0]["pred"][a]["utility"])
                if group == "Review" and level == "locked":
                    shared = p["confidence"] >= cal[group]["cut"]
                    shared_rows.append(dict(dispatch_known=known,
                                            **E.outcomes(record, p, shared, pick)))
                accept = p["hold"] if known else f["pred"] == "held"
                actual = "accept" if accept else pick
                assert actual == d["action"]
                passed = f["ok"] if accept else record["branches"][actual]["ok"]
                assert passed == (d["final"] == "True")
                assert int(d["steps"]) == (0 if accept else record["branches"][actual]["steps"])
                if group == "Old":
                    assert actual == votes[0]["action"]
                totals.append([known, known and p["hold"] and not f["ok"],
                               known and not p["hold"] and f["ok"], passed])
                if level == "all":
                    controls[group].append(actual)
                    if group in ("Vobs", "Old", "Review") and p["hold"] != f["ok"]:
                        current_rows.append(d)
            v = report["levels"][level][group]
            assert [v[k] for k in ("known", "false_release", "false_recovery", "final")] == np.sum(totals, axis=0).tolist()
    table(V.OUT / "exceptions.csv", current_rows)
    table(V.OUT / "review_shared.csv", shared_rows)
    write(V.OUT / "verified.json", dict(checkpoints=len(tests), predictions=len(tests)*len(E.METHODS),
        decisions=len(decisions), no_action_or_oracle_inputs=True,
        dispatch_thresholds={g:cal[g]["cut"] for g in ("Vobs", "Old")},
        shared_review_cut=cal["Review"]["cut"], shared_review=E.stats(shared_rows),
        changed_coverage=sum(r["known"] != r["dispatch_known"] for r in shared_rows),
        changed_vs_old={k:sum(x != y for x, y in zip(v, controls["Old"])) for k, v in controls.items()},
        script_sha=sha(Path("src/vobs57check.py")), start=report["started"], end=E.now()))
    review_files = sorted(V.OUT.iterdir()) + [E.LOCK, Path("src/vobs57check.py")]
    with Path("logs/v054_vobs_evidence.sha256").open("x") as f:
        full = dict(lock["hashes"])
        full[str(E.TEST)] = sha(E.TEST)
        full.update({str(p):sha(p) for p in review_files})
        for p, sha256 in sorted(full.items()):
            print(sha256, p, sep="  ", file=f)
    print("VERIFIED", len(decisions), "decisions in", len(tests), "records")


if __name__ == "__main__":
    main()
