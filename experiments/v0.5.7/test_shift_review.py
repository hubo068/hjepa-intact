"""Synthetic signed-motion, clipping, signal ordering and integrity tests."""
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np


def scene():
    objects = np.zeros((590,2,10))
    objects[:,:,6] = 1.
    arm = np.zeros((590,14))
    arm[:,[6,13]] = 4.5
    arm[:,7] = -.154
    arm[:,9] = .020
    return dict(arm=arm,request=arm.copy(),commands=arm.copy(),objects=objects)


@unittest.skipUnless(all(find_spec(k) for k in ("av","cv2","PIL","scipy")), "Video dependencies")
class ShiftReview(unittest.TestCase):
    def setUp(self):
        import shift_review as r
        self.r = r
        self.names = ["green_brick","red_brick"]
        self.old,self.now = scene(),scene()
        self.now["objects"][25:,1,1] = .03

    def test_write_and_measured_jump(self):
        r = self.r
        obj = self.now["objects"]
        event = dict(r.EVENT,before=obj[24,1,:7].tolist(),requested=obj[25,1,:7].tolist())
        report = r.displacement(event,obj,self.names)
        self.assertEqual(report["observed_xyz_mm"],[0,30,0])
        self.assertTrue(report["post_step_within_tolerance"])
        self.assertEqual((report["before_step"],report["after_step"]),(25,26))
        self.assertEqual(report["other_max_mm"],0)
        for invalid in (dict(event,step=25),dict(event,name="green_brick"),
                        dict(event,requested=event["before"])):
            with self.assertRaises(AssertionError):
                r.displacement(invalid,obj,self.names)
        for target,within in ((.02952884,False),(.02981,True),(.03021,False),(-.03,False)):
            obj[25,1,1] = target
            report = r.displacement(event,obj,self.names)
            self.assertEqual(report["post_step_within_tolerance"],within)
            self.assertEqual(report["post_step_tolerance_mm"],.2)
            self.assertEqual(report["requested_mm"],[0.,30.,0.])
            self.assertAlmostEqual(report["observed_xyz_mm"][1],target*1000.)

    def test_failed_verification_stays_failed(self):
        r = self.r
        stamp = "a"*64
        attempt = dict(task="verify",path=r.FAILED[:-1],result="failed")
        state = dict(status="blocked",plan_sha256=stamp,accepted={},attempts=[attempt])
        with ZipFile(BytesIO(),"w") as z:
            z.writestr("events.json",json.dumps([dict(run_id=r.KEY,version=stamp,completed=5,state="running")]))
            z.writestr(r.FAILED+"receipt.json",json.dumps(dict(plan=stamp,result="failed",attempt=r.FAILED[:-1])))
            z.writestr(r.FAILED+"log.txt","fixture")
            z.writestr("audit/plan.json","{}")
            z.writestr("audit/events.json","[]")
            z.writestr("audit/state.json",json.dumps(dict(run_id=r.AUDIT,status="done",accepted={"verify":{}},
                remaining={"cpu":0},plan_sha256=r.digest(b"{}"),events_sha256=r.digest(b"[]"))))
            status = r.verification(z,state)
            self.assertEqual(status["original_status"],"blocked")
            self.assertEqual(status["audit_status"],"done")
            for bad in (dict(state,status="done"),dict(state,attempts=[attempt,attempt])):
                with self.assertRaises(AssertionError):
                    r.verification(z,bad)
            z.writestr(r.FAILED+"out/result.json","{}")
            with self.assertRaises(AssertionError):
                r.verification(z,state)

    def test_only_first_red_window(self):
        result = self.r.response(self.now,self.old,self.names,None)
        self.assertIsNone(result["close"])
        self.assertIsNone(result["first_red_pick"])
        self.now["arm"][83:210,13] = 2.
        self.now["arm"][83:210,8] = .03
        self.now["objects"][121:160,1,2] = .025
        self.now["arm"][121:160,9] += .025
        # The run starts on step 122, so only 14 held steps count by step 135.
        self.assertIsNone(self.r.response(self.now,self.old,self.names,84)["first_red_pick"])
        self.now["objects"][120,1,2] = .025
        self.now["arm"][120,9] += .025
        result = self.r.response(self.now,self.old,self.names,84)
        self.assertEqual(result["first_red_pick"],121)
        self.assertEqual(result["red_window_peak_lift_mm"],25.)
        self.assertEqual(result["red_close_steps"],[84])

    def test_collision_does_not_equal_hand_correction(self):
        self.now["arm"][83:210,13] = 2.
        self.now["objects"][80:,1,1] = 0.
        result = self.r.response(self.now,self.old,self.names,84)
        self.assertEqual(result["close"]["actual_dy_mm"],0.)
        self.assertEqual(result["close"]["error_xy_mm"],0.)
        self.assertEqual(result["close"]["distance_to_post_shift_xy_mm"],30.)
        self.assertEqual(result["checkpoints"][0]["step"],25)
        self.assertEqual(result["checkpoints"][1]["brick_dy_mm"],30.)
        self.assertIsNone(result["first_red_pick"])

    def test_commands_and_observations_separate(self):
        self.now["arm"][83:210,13] = 2.
        self.now["commands"][35:,8] += .027
        self.now["request"][35:,8] += .029
        self.now["arm"][38:,8] += .026
        result = self.r.response(self.now,self.old,self.names,84)
        self.assertEqual(result["close"]["requested_dy_mm"],29.)
        self.assertEqual(result["close"]["sent_dy_mm"],27.)
        self.assertEqual(result["close"]["actual_dy_mm"],26.)
        self.assertEqual(result["close"]["error_xy_mm"],4.)
        self.assertEqual(result["approach_to_step_55"]["commands"]["first_15mm_step"],36)
        self.assertEqual(result["approach_to_step_55"]["arm"]["first_15mm_step"],39)
        self.assertEqual(result["tcp_change_at_80_mm"],[0.,26.,0.])
        self.assertIsNone(result["first_red_pick"])

    def test_failure_kept_in_denominator(self):
        r = self.r
        with ZipFile(BytesIO(),"w") as z, TemporaryDirectory() as folder:
            z.writestr("events.json","[]")
            z.writestr(r.FAILED+"receipt.json","{}")
            z.writestr(r.FAILED+"log.txt","fixture")
            for k in ("events","plan","state"):
                z.writestr("audit/"+k+".json","{}")
            z.writestr("attempts/fit/1/out/schedule.json",json.dumps(r.SCHEDULE))
            out = Path(folder)
            summary = dict(plan_sha256="a"*64)
            scores = {}
            for v in r.video.JOBS:
                (out/v).mkdir()
                summary[v] = dict(event=v=="C",response=dict(first_red_pick=111))
                scores[v] = dict(physical=summary[v],disturbance=dict(first_red_pick=111))
            with patch.object(r,"check") as check:
                r.checker_inputs(z,out,summary,scores)
            config = check.call_args_list[0].args[3]["experiment"]
            rows = [json.loads(s) for s in (out/"results.jsonl").read_text().splitlines()]
            self.assertEqual([row["id"] for row in rows],config["expected_ids"])
            self.assertEqual([row["score"] for row in rows],[1,0])
            red = [json.loads(s) for s in (out/"pickup/results.jsonl").read_text().splitlines()]
            self.assertEqual([row["score"] for row in red],[1,1])
            progress = check.call_args_list[2].args[3]["progress"]
            self.assertEqual(progress["expected_total"],1)
            self.assertEqual(progress["run_id"],"v057_shift_audit")
            self.assertEqual(progress["events"],"audit/events.json")
            self.assertEqual((out/"events.json").read_bytes(),b"[]")
            self.assertEqual((out/"audit/events.json").read_bytes(),b"{}")
