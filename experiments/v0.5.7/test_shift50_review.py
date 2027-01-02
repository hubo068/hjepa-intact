"""Synthetic step-50 review tests. Fixtures are never scored as new recordings."""
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from test_shift_review import scene


@unittest.skipUnless(all(find_spec(k) for k in ("av","cv2","PIL","scipy")), "Video dependencies")
class Review50(unittest.TestCase):
    def setUp(self):
        import shift50_review as r
        self.r = r
        self.names = ["green_brick","red_brick"]
        self.old,self.now = scene(),scene()
        self.now["objects"][49:,1,1] = .03

    def test_starts_after_frame_49(self):
        r = self.r
        self.old["arm"][48,8] = self.now["arm"][48,8] = .1
        self.now["arm"][83:210,13] = 2.
        self.now["commands"][50:,8] = .027
        self.now["request"][50:,8] = .029
        self.now["arm"][53:,8] = .026
        result = r.response(self.now,self.old,self.names,84)
        self.assertEqual(result["reach_before_mm"],100)
        self.assertEqual(result["before_close"]["commands"]["first_15mm_step"],51)
        self.assertEqual(result["before_close"]["arm"]["first_15mm_step"],54)
        self.assertEqual(result["before_close"]["last_step"],83)
        self.assertEqual(result["close"]["actual_dy_mm"],26)
        self.assertEqual(result["close"]["error_xy_mm"],4.)
        frames = {d["step"]:d for d in result["checkpoints"]}
        self.assertEqual(frames[49]["brick_dy_mm"],0)
        self.assertEqual(frames[50]["brick_dy_mm"],30)
        self.assertEqual(frames[50]["sent_dy_mm"],0)
        self.assertEqual(frames[51]["sent_dy_mm"],27)
        self.assertEqual(frames[51]["requested_dy_mm"],29)
        self.assertEqual(r.early.EVENT["step"],26)

    def test_bump_at_closure_does_not_count_as_preclose_response(self):
        self.now["arm"][83:,13] = 2.
        self.now["arm"][83:,8] = .03
        report = self.r.response(self.now,self.old,self.names,84)
        self.assertEqual(report["close"]["actual_dy_mm"],30.)
        self.assertEqual(report["before_close"]["arm"]["max_abs_dy_mm"],0.)
        self.assertIsNone(report["first_red_pick"])
        self.assertIsNone(report["before_close"]["arm"]["first_15mm_step"])

    def test_realized_motion_does_not_imply_a_new_command(self):
        self.now["arm"][65:70,8] += .012
        res = self.r.response(self.now,self.old,self.names,None)
        moves = res["red_window_vs_baseline"]
        self.assertEqual(moves["arm"]["first_different_step"],66)
        self.assertEqual(moves["arm"]["different_steps"],5)
        self.assertEqual(moves["commands"]["different_steps"],0)
        self.assertEqual(moves["request"]["different_steps"],0)
        self.assertEqual(res["before_close"]["commands"]["max_abs_dy_mm"],0.)

    def test_tolerance_measured_at_new_boundary(self):
        r = self.r
        obj = self.now["objects"]
        item = dict(r.EVENT,before=obj[48,1,:7].tolist(),requested=obj[49,1,:7].tolist())
        obj[49,1,1] = .029529
        with patch.object(r.early,"EVENT",r.EVENT):
            d = r.early.displacement(item,obj,self.names)
            self.assertEqual((d["before_step"],d["after_step"]),(49,50))
            self.assertFalse(d["post_step_within_tolerance"])
            self.assertEqual(d["requested_mm"],[0.,30.,0.])
            self.assertAlmostEqual(d["observed_xyz_mm"][1],29.529)
            for bad in (dict(item,step=26),dict(item,requested=obj[49,1,:7].tolist())):
                with self.assertRaises(AssertionError):
                    r.early.displacement(bad,obj,self.names)

    def test_goal_changes_are_observations(self):
        c = dict(recheck_step=35,recheck=dict(color=0,points=[[.1,.2]]*2,updated=None))
        goals = [[100.,200.]]*23
        summary = dict(C=dict(policy=c),
                       R12=dict(policy=dict(pick_target_xy_mm=goals),dispatch=dict(pick=[.1,.2])))
        result = self.r.policy_evidence(summary)
        self.assertFalse(result["recheck_updated"])
        self.assertEqual(result["r12_pick_goal_max_change_mm"],0)
        goals[-1] = [100.,205.]
        self.assertEqual(self.r.policy_evidence(summary)["r12_pick_goal_max_change_mm"],5)
        c["recheck_step"] = 55
        with self.assertRaises(AssertionError):
            self.r.policy_evidence(summary)

    def test_whole_episode_and_pickup_both_keep_misses(self):
        r = self.r
        with ZipFile(BytesIO(),"w") as z, TemporaryDirectory() as folder:
            z.writestr("events.json","[]")
            z.writestr("plan.json","{}")
            z.writestr("attempts/fit/1/out/schedule.json",json.dumps(r.SCHEDULE))
            summary,scores = {},{}
            out = Path(folder)
            for v in r.video.JOBS:
                summary[v] = dict(event=False,response=dict(first_red_pick=None))
                scores[v] = dict(physical=summary[v],disturbance=summary[v]["response"])
            with patch.object(r,"check") as check:
                r.checker_inputs(z,out,summary,scores)
            for i,root in enumerate((out,out/"pickup")):
                cfg = check.call_args_list[i].args[3]["experiment"]
                rows = [json.loads(s) for s in (root/"results.jsonl").read_text().splitlines()]
                self.assertEqual([row["id"] for row in rows],cfg["expected_ids"])
                self.assertEqual([row["score"] for row in rows],[0,0])
                self.assertTrue(all(row["run_id"] == r.KEY for row in rows))
            progress = check.call_args_list[2].args[3]["progress"]
            self.assertEqual(progress["expected_total"],6)
            self.assertEqual(progress["run_id"],r.KEY)
            self.assertEqual(progress["events"],"events.json")

    def test_every_receipt_bound_to_plan(self):
        r = self.r
        with ZipFile(BytesIO(),"w") as z:
            tasks = [dict(id=k,outputs=["result.json"],cost=dict(episodes=1,gpu_seconds=10))
                     for k in r.STAGES]
            frozen = dict(plan=dict(run_id=r.KEY,tasks=tasks))
            blob = json.dumps(frozen).encode()
            stamp = r.digest(blob)
            z.writestr("plan.json",blob)
            events = json.dumps([dict(run_id=r.KEY,version=stamp,state="done",completed=6)]).encode()
            z.writestr("events.json",events)
            state = dict(plan_sha256=stamp,run_id=r.KEY,status="done",active=None,owner=None,remaining={},
                         attempts=[],accepted={},events_sha256=r.digest(events))
            for k in r.STAGES:
                prefix = f"attempts/{k}/1"
                item = dict(plan=stamp,stage=k,result=dict(episodes=1,frames=590,gpu_seconds=9))
                raw = json.dumps(item).encode()
                z.writestr(prefix+"/out/result.json",raw)
                record = dict(plan=stamp,result="accepted",attempt=prefix,hashes={"result.json":r.digest(raw)})
                z.writestr(prefix+"/receipt.json",json.dumps(record))
                state["accepted"][k] = dict(path=prefix,hashes=record["hashes"])
                state["attempts"].append(dict(record,task=k,path=prefix))
            z.writestr("state.json",json.dumps(state))
            self.assertEqual(tuple(r.records(z,frozen,state)),r.STAGES)
            for broken in (dict(state,status="blocked"),dict(state,attempts=state["attempts"][:-1])):
                with self.assertRaises(AssertionError):
                    r.records(z,frozen,broken)
            state["accepted"]["r12"]["hashes"]["result.json"] = "0"*64
            with self.assertRaises(AssertionError):
                r.records(z,frozen,state)
