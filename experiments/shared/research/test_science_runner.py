"""CPU-only runner integration tests. No training data, network or simulator."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import science_runner as R


def example():
    # Trusted job, loaded with the same runpy path as a future experiment.
    path = Path(os.environ["HJ_TASK_DIR"])
    needs = {k: Path(p) for k, p in json.loads(os.environ["HJ_NEEDS"]).items()}
    arg = sys.argv[1]
    if arg == "transient" and path.parent.name == "1":
        sys.exit(75)
    if arg == "bad":
        raise ValueError("deliberate engineering failure")
    if arg == "missing":
        return
    if arg == "drift":
        plan = R.read(path.parents[3]/"plan.json")["plan"]
        # Modify only the private test fixture created by setUp.
        target = R.ROOT/plan["inputs"][0]
        if target != path.parents[5]/"inputs.json" or not target.is_relative_to(R.ROOT/"tmp"):
            raise ValueError("not a test input")
        R.save(target, {"label":"changed during work"})
    observed = {k: R.read(v/"row.json")["score"] for k, v in needs.items()}
    R.save(path/"row.json", dict(task=os.environ["HJ_TASK_ID"], score=0, outcome="empty_grasp",
                                 inputs=observed, output_dir=str(path),
                                 sha=os.environ["HJ_PLAN_SHA256"], arg=arg))


def job(key="pilot", arg="policy", needs=()):
    source = Path(__file__).resolve().relative_to(R.ROOT).as_posix()
    return dict(id=key, script=source, needs=list(needs), args=[arg], outputs=["row.json"],
                attempts=2, cost={"cpu":1})


class RunnerTests(unittest.TestCase):
    def setUp(self):
        scratch = R.ROOT/"tmp"
        scratch.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.d = self.base/"nested"/"check"
        self.source = self.base/"inputs.json"
        R.save(self.source, {"label":"test"})
        self.plan = dict(run_id="test", budget={"cpu":3,"gpu":0},
                         inputs=[self.source.relative_to(R.ROOT).as_posix()],
                         tasks=[job(), job("assess","measure",["pilot"])])

    def test_real_entry_and_reattach(self):
        version = R.freeze(self.plan, self.d)
        initial = R.run(self.d, version)
        path = self.d/initial["accepted"]["assess"]["path"]/"out"
        result = R.read(path/"row.json")
        self.assertEqual(result, dict(task="assess",score=0,outcome="empty_grasp",
                         inputs={"pilot":0},output_dir=str(path),sha=version,arg="measure"))
        self.assertEqual(initial["status"], "done")
        self.assertEqual(initial["remaining"], {"cpu":1,"gpu":0})
        def snapshot():
            return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in
                    (self.d/"state.json", self.d/"events.json")}
        original = snapshot()
        repeat = R.run(self.d, version)
        self.assertEqual(repeat, initial)
        self.assertEqual(snapshot(), original)
        R.save(self.source, {"label":"changed"})
        with self.assertRaisesRegex(ValueError, "drift"):
            R.run(self.d, version)
        self.assertEqual(snapshot(), original)

    def test_done_does_not_skip_verdict_or_progress(self):
        version = R.freeze(self.plan, self.d)
        R.run(self.d, version)
        with patch("science_checks.accept", return_value={"mode":"changed"}):
            with self.assertRaisesRegex(ValueError, "verdict drift"):
                R.run(self.d, version)
        R.save(self.d/"events.json", [])
        with self.assertRaisesRegex(ValueError, "progress evidence drift"):
            R.run(self.d, version)
        self.assertEqual(len(R.status(self.d)["attempts"]), 2)

    def test_input_changes_during_work_and_acceptance(self):
        self.plan["tasks"] = [job(arg="drift")]
        version = R.freeze(self.plan, self.d)
        with self.assertRaisesRegex(ValueError, "failed"):
            R.run(self.d, version)
        attempt = R.status(self.d)["attempts"][0]
        self.assertIn("input drift", attempt["reason"])
        self.assertNotIn("hashes", attempt)
        R.save(self.source, {"label":"test"})
        self.plan["tasks"] = [job()]
        other = self.base/"late"
        version = R.freeze(self.plan, other)
        with patch("science_checks.accept", side_effect=lambda *_: R.save(self.source, {"drift":1})):
            with self.assertRaisesRegex(ValueError, "input drift"):
                R.run(other, version)
        self.assertEqual(R.status(other)["status"], "blocked")

    def test_approval_input_and_ledger(self):
        version = R.freeze(self.plan, self.d)
        with self.assertRaisesRegex(ValueError, "approval"):
            R.run(self.d, "unapproved")
        R.save(self.source, {"label":"changed"})
        with self.assertRaisesRegex(ValueError, "drift"):
            R.run(self.d, version)
        self.assertFalse(R.status(self.d)["attempts"])
        R.save(self.source, {"label":"test"})
        state = R.read(self.d/"state.json")
        state["remaining"]["cpu"] += 100
        R.save(self.d/"state.json", state)
        with self.assertRaisesRegex(ValueError, "ledger"):
            R.run(self.d, version)

    def test_damaged_primary_not_automatically_retrained(self):
        version = R.freeze(self.plan, self.d)
        first = R.run(self.d, version)
        path = self.d/first["accepted"]["pilot"]["path"]/"out"/"row.json"
        path.write_text("corrupt", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "damaged"):
            R.run(self.d, version)
        blocked = R.status(self.d)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(len(blocked["attempts"]), 2)
        self.assertEqual(blocked["accepted"], {})
        self.assertNotIn("science", blocked)
        self.assertEqual(path.read_text(), "corrupt")

    def test_lost_acknowledgement_rechecks_artifacts_without_rerun(self):
        version = R.freeze(self.plan, self.d)
        first = R.run(self.d, version)
        pilot = self.d/first["accepted"]["pilot"]["path"]
        original = pilot/"receipt.json"
        original.rename(pilot/"receipt.withheld")
        second = R.run(self.d, version)
        self.assertEqual(second["accepted"], first["accepted"])
        self.assertEqual(second["remaining"], first["remaining"])
        self.assertEqual(len(second["attempts"]), 2)
        self.assertTrue(second["attempts"][0]["receipt_recovered"])
        self.assertEqual(R.read(pilot/"recovered.json"), R.read(pilot/"receipt.withheld"))
        (pilot/"out"/"row.json").write_text("damaged", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "damaged"):
            R.run(self.d, version)
        self.assertEqual(R.status(self.d)["accepted"], {})

    def test_transient_and_budget(self):
        self.plan["tasks"] = [job(arg="transient")]
        self.plan["budget"]["cpu"] = 1
        version = R.freeze(self.plan, self.d)
        with self.assertRaisesRegex(ValueError, "budget"):
            R.run(self.d, version)
        self.assertEqual(len(R.status(self.d)["attempts"]), 1)
        other = self.base/"budget_ok"
        self.plan["budget"]["cpu"] = 2
        version = R.freeze(self.plan, other)
        records = R.run(other, version)["attempts"]
        self.assertEqual([r["result"] for r in records], ["transient","accepted"])

    def test_deterministic_and_independent_branch(self):
        self.plan["tasks"] = [job(arg="bad"),job("missing","missing"),job("free")]
        version = R.freeze(self.plan, self.d)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "failed"):
                R.run(self.d, version)
        state = R.status(self.d)
        self.assertEqual([r["result"] for r in state["attempts"]], ["failed","failed","accepted"])
        self.assertEqual(list(state["accepted"]), ["free"])
        self.assertTrue((self.d/"attempts/pilot/1/log.txt").is_file())

    def test_invalid_plans(self):
        for spec in (dict(script="tmp/other.py"), dict(tries=4, attempts=3),
                     dict(outputs=["../outside"]),dict(needs=["pilot"]),
                     dict(cost={"gpu":1}), dict(args="not an argv list")):
            self.plan["tasks"] = [dict(job(), **spec)]
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                R.freeze(self.plan, self.d)
        for directory in ("../SimAgent", "runs", "data/experiment"):
            with self.assertRaises(ValueError):
                R.work(directory)
        self.assertFalse(self.d.exists())

    def test_real_interruption(self):
        evidence = R.drill(self.d)
        self.assertEqual(evidence["status"], "PASS")
        events = R.read(self.d/"events.json")
        self.assertEqual([i["completed"] for i in events],[0,1,2,3,4,4])
        state = R.status(self.d)
        self.assertEqual(state["attempts"][2]["exit"], 71)
        self.assertEqual(state["attempts"][2]["result"], "interrupted")
        self.assertEqual(state["attempts"][4]["result"], "damaged")
        self.assertFalse(state["live"]["coordinator_lock"])
        self.assertFalse(state["live"]["worker_lock"])


if __name__ == "__main__":
    if os.environ.get("HJ_TASK_ID") and len(sys.argv) == 2:
        example()
    else:
        unittest.main()
