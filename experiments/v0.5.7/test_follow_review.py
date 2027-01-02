"""Offline checks for the two policies and the distinction between late and early lifts."""
from io import BytesIO
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ("av","cv2","PIL","scipy")), "Video dependencies")
class FollowReview(unittest.TestCase):
    def setUp(self):
        import follow_review as r
        self.r = r

    def gate_fixture(self):
        hand = np.zeros((590,7))
        hand[:,2] = -.216
        request = np.zeros_like(hand)
        request[:,6] = 4.5
        request[30:35,6] = 3.5
        items = [dict(step=t,mode="close" if t==30 else "reach",close=t==30,
                      visible=t==20,age=(t-20)//5,pending=False,
                      target=[.154,0.],xy_mm=0.,z_mm=0.,color=0) for t in (20,25,30)]
        return items,hand,request

    def test_close_uses_measured_hand_and_age(self):
        items,arm,request = self.gate_fixture()
        g = self.r.gate(items,arm,request)
        self.assertEqual((g["step"],g["first_request_step"],g["age_steps"]),(30,31,10))
        for change in (dict(age=0),dict(pending=True),dict(step=65,age=9)):
            altered = [*items[:-1],dict(items[-1],**change)]
            with self.assertRaises(AssertionError):
                self.r.gate(altered,arm,request)
        for axis,field in ((0,"xy_mm"),(2,"z_mm")):
            shifted = arm.copy()
            shifted[29,axis] += .008
            with self.assertRaises(AssertionError):
                self.r.gate([*items[:-1],dict(items[-1],**{field:8.})],shifted,request)
        request[21,6] = 3.6
        with self.assertRaises(AssertionError):
            self.r.gate(items,arm,request)

    def test_no_closure_on_abort(self):
        items,arm,request = self.gate_fixture()
        items[-1].update(mode="abort",close=False)
        request[:,6] = 4.5
        self.assertIsNone(self.r.gate(items,arm,request))

    def test_packet_gap_or_stale_step(self):
        items,_,_ = self.gate_fixture()
        rows = [dict(meta={}) for _ in range(4)] + [dict(meta=dict(tracking=m)) for m in items]
        self.assertEqual(self.r.verify_track(rows)[0],items)
        rows[5]["meta"].clear()
        with self.assertRaises(AssertionError):
            self.r.verify_track(rows)
        rows[5]["meta"]["tracking"] = dict(items[1],step=20)
        with self.assertRaises(AssertionError):
            self.r.verify_track(rows)

    def test_late_lift_does_not_pass_first_window(self):
        from test_shift_review import scene
        a = scene()
        a["arm"][110:,13] = 2.
        for start,end in ((119,124),(125,155)):
            a["objects"][start:end,1,2] = .030
            a["arm"][start:end,9] += .030
        spans = self.r.held_spans(a["arm"],a["objects"][:,1])
        self.assertEqual(spans,[[120,124],[126,155]])
        m = self.r.late.response(a,scene(),["green_brick","red_brick"],111)
        self.assertIsNone(m["first_red_pick"])
        self.assertAlmostEqual(m["red_window_peak_lift_mm"],30.)
        a["objects"][124,1,2] = .03
        a["arm"][124,9] += .03
        m = self.r.late.response(a,scene(),["green_brick","red_brick"],111)
        self.assertEqual(m["first_red_pick"],120)

    def test_shards_and_progress(self):
        with ZipFile(BytesIO(),"w") as z, TemporaryDirectory() as d:
            z.writestr("attempts/fit/1/out/schedule.json",b"{}")
            z.writestr("plan.json",b"{}")
            z.writestr("events.json",b"[]")
            summary = {v:dict(event=v=="follow",response=dict(first_red_pick=None),
                              red_complete=True,intervals=dict(red=[120,172]),placed=dict(red=True))
                       for v in self.r.LABELS}
            scores = {v:dict(physical=row,disturbance=row["response"]) for v,row in summary.items()}
            out = Path(d)
            with patch.object(self.r,"check") as check:
                self.r.checker_inputs(z,out,summary,scores)
            for folder,expected in ((out,[0,1]),(out/"pickup",[0,0]),(out/"red_complete",[1,1])):
                lines = [json.loads(t) for t in (folder/"results.jsonl").read_text().splitlines()]
                self.assertEqual([row["score"] for row in lines],expected)
                self.assertEqual([row["id"] for row in lines],[f"{self.r.SEED}_{v}" for v in self.r.LABELS])
            self.assertEqual(check.call_args_list[-1].args[-1]["progress"]["expected_total"],6)
            self.assertEqual(len(self.r.LABELS),2)

    def manifest(self,z,baseline_seconds=200,stages=None):
        r = self.r
        stages = stages or r.STAGES
        tasks = [dict(id=k,outputs=["result.json"],attempts=1,
                      cost=dict(episodes=1,gpu_seconds=300) if k in r.LABELS else dict(cpu=1))
                 for k in stages]
        plan = dict(plan=dict(run_id=r.KEY,tasks=tasks,budget=dict(cpu=4,episodes=2,gpu_seconds=600)))
        raw = json.dumps(plan).encode()
        z.writestr("plan.json",raw)
        stamp = r.digest(raw)
        events = json.dumps([dict(run_id=r.KEY,version=stamp,state="done",completed=len(tasks))]).encode()
        z.writestr("events.json",events)
        state = dict(run_id=r.KEY,plan_sha256=stamp,status="done",owner=None,active=None,remaining={},
                     attempts=[],accepted={},events_sha256=r.digest(events))
        for k in stages:
            p = f"attempts/{k}/1"
            result = dict(episodes=1,gpu_seconds=baseline_seconds if k=="baseline" else 200,
                          frames=590,training=False,updates=0)
            value = json.dumps(dict(plan=stamp,stage=k,result=result)).encode()
            z.writestr(p+"/out/result.json",value)
            hashes = {"result.json":r.digest(value)}
            item = dict(plan=stamp,attempt=p,result="accepted",hashes=hashes)
            z.writestr(p+"/receipt.json",json.dumps(item))
            state["attempts"].append(dict(item,path=p,task=k))
            state["accepted"][k] = dict(path=p,hashes=hashes)
        z.writestr("state.json",json.dumps(state))

    def test_manifest_and_output_hashes(self):
        r = self.r
        with ZipFile(BytesIO(),"w") as z:
            self.manifest(z)
            self.assertEqual(tuple(r.records(z)[1]),("unit","pilot","fit","baseline","follow","verify"))
            z.writestr("extra.txt",b"x")
            with self.assertRaises(AssertionError):
                r.records(z)

    def test_requires_fresh_baseline_and_both_time_limits(self):
        for kwargs in (dict(baseline_seconds=301),dict(stages=("unit","pilot","fit","follow","verify"))):
            with ZipFile(BytesIO(),"w") as z:
                self.manifest(z,**kwargs)
                with self.assertRaises(AssertionError):
                    self.r.records(z)
