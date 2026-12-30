"""Boundaries at the daily entry and evidence export, without SSH."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import science_entry as entry
import science_example as toy
import science_remote as remote
import science_runner as runner


class DailyTests(unittest.TestCase):
    def setUp(self):
        tmp=runner.ROOT/"tmp"
        tmp.mkdir(exist_ok=True)
        d=TemporaryDirectory(dir=tmp)
        self.addCleanup(d.cleanup)
        self.base=Path(d.name)
        self.plan=toy.plan("contract_day")
        self.id=self.plan["run_id"]

    def test_upload_scope(self):
        if entry.SERVER:
            self.skipTest("checkout-only plan staging")
        p=self.base/"demo.json"
        runner.save(p,self.plan)
        self.assertEqual(entry.plan_file(p,self.id),self.plan)
        for file in (p.with_suffix(".ps1"),runner.ROOT/".server_automation/test.json",
                     runner.ROOT/"tmp"/".."/p.name,p.with_name("*.json")):
            with self.assertRaises(ValueError):
                entry.plan_file(file,self.id)
        with self.assertRaises(ValueError):
            entry.plan_file(p,"wrong_run")
        self.plan["research"]["blind_access"]=True
        runner.save(p,self.plan)
        with self.assertRaises(ValueError):
            entry.plan_file(p,self.id)

    def test_workflow_wrong_public_effect(self):
        from science_delivery import workflow_claims
        # No private archive dependency, only a synthetic, easily checked example.
        s=dict(counts=dict(T=dict(native=2,bridge=1,event=0)),tests={})
        actor=dict(execution={})
        from science_checks import BASELINE, PANELS
        doc=BASELINE+" 1,200 局、136,800 个双臂动作包 40 个根布局 尚未确认 INTACT\n| T | 2 | 1 | 0 |\n"
        for panel,label in zip(PANELS,("先导","主对照","去纠正样本 Clean","进度替换")):
            n=PANELS[panel]
            actor["execution"][panel]=dict(episodes=n,bridge=1,policy_failures=n-1,
                                             packets=n*114,edit_steps=0,empty_grasps=2)
            doc+=f"| {label} | sample | 1/{n} | {n-1} | {n*114:,} | 0 | 2 |\n"
        for k in ("BC","I00","Inv","Fwd","Blind"):
            s["tests"]["Split-"+k]=dict(ci=[-.1,.2],votes=dict(wins=3,losses=1),delta=.1,holm=.95)
            doc+=f"| Split − {k} | 3 / 1 | +10.000 | −10.000 至 +20.000 | 0.9500 |\n"
        workflow_claims(doc,s,actor)
        for phrase in ("1/960","0.9500","3 / 1","−10.000","40 个根布局"):
            with self.assertRaises(ValueError):
                workflow_claims(doc.replace(phrase,"bad",1),s,actor)

    def test_reconnect_and_export(self):
        root=self.base
        runs=root/"jobs"
        job=runs/self.id
        (root/"uploads").mkdir()
        sha=runner.freeze(self.plan,job)
        self.assertEqual(remote.inventory(runs)[0]["status"],"frozen")
        with self.assertRaises(ValueError):
            remote.export_trial(root,job,sha)
        runner.run(job,sha)
        row=remote.inventory(runs)[0]
        self.assertEqual((row["attempts"],row["accepted"],row["status"]),(5,5,"done"))
        dest=remote.export_trial(root,job,sha)
        before=dest.read_bytes()
        runner.run(job,sha)
        self.assertEqual(before,remote.export_trial(root,job,sha).read_bytes())
        (job/"events.json").write_text("[]")
        with self.assertRaises(ValueError):
            remote.export_trial(root,job,sha)
        self.assertEqual(before,dest.read_bytes())
        (job/"state.json").write_text("{")
        self.assertEqual(remote.inventory(runs)[0]["status"],"inspect")
