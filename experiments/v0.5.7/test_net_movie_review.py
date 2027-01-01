"""Synthetic timing, clock, release and input checks. No recordings or GPU needed."""
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from test_hl_score import episode


@unittest.skipUnless(all(find_spec(k) for k in ("av","cv2","PIL","scipy")), "Video dependencies")
class ReviewTests(unittest.TestCase):
    def setUp(self):
        import net_movie_review as review
        self.r = review

    def test_one_based_clocks_and_release(self):
        arm,obj,names,home = episode()
        phys = self.r.score._physical(arm,obj,names,home)
        red = self.r.pieces(arm,obj,names,phys)["red"]
        self.assertEqual(red["pickup_15"]["step"],166)
        self.assertEqual(red["transfer_steps"],[166,205])
        for field in ("open_5","released_5","first_stable_25"):
            self.assertEqual(red[field],dict(step=206,seconds=206/30))
        self.assertEqual(red["end_xyz_mm"],[0.,0.,0.])
        obj[-1,0,0] += .09
        phys = self.r.score._physical(arm,obj,names,home)
        red = self.r.pieces(arm,obj,names,phys)["red"]
        self.assertFalse(red["placed_final"])
        self.assertAlmostEqual(red["end_xyz_mm"][0],90.)
        self.assertEqual(red["first_stable_25"]["step"],206)

    def test_no_hold_not_a_release(self):
        arm,obj,names,home = episode()
        arm[:,13] = 4.5
        phys = self.r.score._physical(arm,obj,names,home)
        red = self.r.pieces(arm,obj,names,phys)["red"]
        for field in ("pickup_15","transfer_steps","open_5","released_5","first_stable_25"):
            self.assertIsNone(red[field])
        self.assertTrue(red["placed_final"])

    def test_start_distance_and_orientation(self):
        arm,obj,names,_ = episode()
        a,b = (dict(arm=arm[19].copy(),objects=dict(zip(names,obj[19].copy()))) for _ in range(2))
        b["objects"][names[0]][:3] += [.003,-.004,0.]
        b["objects"][names[0]][6] *= -1
        b["arm"][7] += .001
        compare = self.r.start_delta(a,b)
        self.assertEqual(compare["wrist_distance_mm"],[0.,1.])
        self.assertAlmostEqual(compare["max_object_mm"],5.)
        self.assertAlmostEqual(compare["objects"][names[0]]["angle_deg"],0.)

    def test_blocked_original_separate_cpu_verification(self):
        r = self.r
        stamp = "a"*64
        attempt = dict(task="verify",path=r.FAILED[:-1],result="failed")
        state = dict(status="blocked",accepted=dict.fromkeys(("unit","pilot","fit","evaluate")),
                     attempts=[attempt])
        original = json.dumps([dict(run_id=r.video.NET,version=stamp,completed=4,state="running")])
        plan = json.dumps(dict(plan=dict(run_id=r.REPAIR),files={})).encode()
        done = json.dumps([dict(run_id=r.REPAIR,version=r.digest(plan),completed=1,state="done")])
        cpu = dict(run_id=r.REPAIR,status="done",plan_sha256=r.digest(plan),accepted={"verify":{}},
                   events_sha256=r.digest(done.encode()),remaining=dict(cpu=0))
        with ZipFile(BytesIO(),"w") as z, TemporaryDirectory() as folder:
            z.writestr("attempts/fit/1/out/schedule.json",json.dumps(r.net.JOB))
            z.writestr("events.json",original)
            z.writestr(r.FAILED+"receipt.json",json.dumps(dict(plan=stamp,attempt=attempt["path"],
                                                              result="failed")))
            z.writestr(r.FAILED+"log.txt","fixture")
            z.writestr("repair/plan.json",plan)
            z.writestr("repair/events.json",done)
            z.writestr("repair/state.json",json.dumps(cpu))
            with patch.object(r.video,"repaired",return_value={"event":False},create=True) as repaired:
                self.assertEqual(r.offline_score(z,state,stamp),{"event":False})
                self.assertEqual(state["status"],"blocked")
                for bad in (dict(state,status="done"),dict(state,attempts=[attempt,attempt]),
                            dict(state,accepted={**state["accepted"],"verify":{}})):
                    with self.assertRaises(AssertionError):
                        r.offline_score(z,bad,stamp)
                z.writestr(r.FAILED+"out/result.json","{}")
                with self.assertRaises(AssertionError):
                    r.offline_score(z,state,stamp)
                repaired.assert_called_once_with(z)
            out = Path(folder)
            with patch.object(r,"check") as check:
                r.checker_inputs(z,out,r.video.NET,stamp,False,False)
            self.assertEqual((out/"events.json").read_bytes(),original.encode())
            self.assertEqual((out/"repair/events.json").read_bytes(),done.encode())
            self.assertEqual([c.args[2] for c in check.call_args_list],["research_check","ops_check"])
            progress = check.call_args.args[3]["progress"]
            self.assertEqual(progress["run_id"],r.REPAIR)
            self.assertEqual(progress["expected_version"],r.digest(plan))
            self.assertEqual(progress["events"],"repair/events.json")
            self.assertEqual(progress["expected_total"],1)
            self.assertTrue(progress["require_done"])

    def test_no_target_and_actual_history(self):
        import sensor65
        import vision100
        r = self.r
        arm = np.zeros((590,14))
        arm[:,2] = np.arange(590)*.001
        issued = arm.copy()
        raw = sensor65.tcp(arm[20:].reshape(114,5,14))
        robot,prev = sensor65.measurements(*(x[15:585].reshape(114,5,14) for x in (arm,issued)))
        data = dict(robot=robot,prev=prev,raw=raw,affine=raw,views=np.zeros((114,3,384)))
        image = np.zeros((180,320,3),np.uint8)
        jpeg = r.cv2.imencode(".jpg",image)[1].tobytes()
        vision = vision100.Vision(True)
        inputs = [vision.step(q,image) for q in range(118)][4:]
        data.update(dict(zip(("ids","skills","goals"),map(np.stack,zip(*inputs)))))
        arrays = BytesIO()
        np.savez(arrays,**data)
        with ZipFile(BytesIO(),"w") as z:
            z.writestr(r.movie.PREFIX+"network.npz",arrays.getvalue())
            z.writestr(r.movie.PREFIX+"vision100.json",json.dumps(vision.record()))
            for q in vision100.TICKS:
                z.writestr(r.movie.PREFIX+r.hl_record.frame_name(5*q),jpeg)
            for q in range(4,118):
                for side in (1,2):
                    z.writestr(r.movie.PREFIX+r.net.wrist_name(q,side),jpeg)
            report = r.network_audit(z,arm,issued,issued)
            self.assertEqual(report["targets"],[False]*3)
            self.assertEqual(report["wrist_frames"],228)
            arm[584,7] += .01
            with self.assertRaises(AssertionError):
                r.network_audit(z,arm,issued,issued)
