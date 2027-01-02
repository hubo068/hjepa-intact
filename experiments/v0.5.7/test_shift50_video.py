"""Synthetic sealed takes for the later displacement and player controls."""
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile


@unittest.skipUnless(all(find_spec(x) for x in ("av","cv2","numpy","PIL")), "Video dependencies")
class Shift50Video(unittest.TestCase):
    def setUp(self):
        import shift50_video as v
        self.v = v
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.enterContext(patch.object(v.h,"TOTAL",55))
        for job in v.JOBS.values():
            self.enterContext(patch.dict(job,packets=11))

    def fixture(self,step=50,jump=29.34,frame_count=0,corrupt=False,state="done",trace=7,offset=0.):
        import cv2
        import numpy as np

        def encode(x):
            return json.dumps(x).encode()

        v = self.v
        accepted = dict.fromkeys(("unit","pilot","fit"),{})
        reports = {}
        with ZipFile(self.base/v.ARCHIVE,"x") as z:
            plan = encode(dict(plan=dict(run_id=v.RUN,campaign=dict(schedule=v.SCHEDULE))))
            stamp = sha256(plan).hexdigest()
            z.writestr("plan.json",plan)
            z.writestr("events.json",b"[]")

            def task(name,files):
                path = f"attempts/{name}/1"
                hashes = {f:sha256(data).hexdigest() for f,data in files.items()}
                accepted[name] = dict(path=path,hashes=hashes)
                receipt = dict(attempt=path,hashes=hashes,plan=stamp,result="accepted")
                z.writestr(path+"/receipt.json",encode(receipt))
                for f,data in files.items():
                    if name=="verify" and corrupt:
                        data += b" "
                    z.writestr(path+"/out/"+f,data)

            for i,(variant,job) in enumerate(v.JOBS.items()):
                block = np.zeros((v.h.TOTAL,1,1,7))
                dy = jump+i*offset
                block[step-1:,0,0,1] = dy/1000.
                binary = BytesIO()
                np.savez(binary,objects=block)
                cfg = dict(job=job,task="sort_blocks",dt=1/v.h.FPS,objects=["red_brick"])
                event = dict(v.EVENT,step=step,before=[0.]*7,requested=[0.,.03]+[0.]*5)
                files = {"config.json":encode(cfg),"shift.json":encode(event),"state.npz":binary.getvalue()}
                d = dict(command_mm=[0.,30.,0.],jump_mm=[0.,dy,0.],post_step_tolerance_mm=.2,
                         post_step_within_tolerance=abs(dy-30.)<=.2)
                if not i:
                    d["red_recheck_at_35"] = check = dict(color=0,updated=None)
                    files["trace.jsonl"] = b"{}\n"*7+encode(dict(q=trace,meta=dict(recheck=check)))
                reports[variant] = dict(disturbance=d)
                for t in range(1,frame_count+1):
                    img = np.full((720,1280,3),40+90*i+t,np.uint8)
                    x = 400-100*int(t>=step)
                    img[160:230,x:x+70] = [10,15,230]
                    files[f"front/{t:04d}.jpg"] = cv2.imencode(".jpg",img)[1].tobytes()
                task(variant.lower(),files)
            task("verify",{"result.json":encode(dict(plan=stamp,stage="verify",result=reports))})
            z.writestr("state.json",encode(dict(run_id=v.RUN,status=state,plan_sha256=stamp,
                                                events_sha256=sha256(b"[]").hexdigest(),accepted=accepted)))

    def test_both_views_change_at_50(self):
        v = self.v
        self.fixture(frame_count=55)
        untouched = self.base/"play_shift.html"
        untouched.write_bytes(b"earlier player")
        result = v.export(self.base)
        self.assertEqual(result,v.export(self.base))
        self.assertEqual((v.original.STEP,v.original.RUN),(26,"v057_shift"))
        self.assertEqual(untouched.read_bytes(),b"earlier player")
        self.assertEqual(result["frames"],55)
        self.assertEqual(result["event_pts_s"],49/30)
        self.assertTrue(result["pts_verified"])
        self.assertIn("29.34 mm",result["caption"])
        self.assertFalse(result["measurements"]["R12"]["post_step_within_tolerance"])
        for i,screen in enumerate(v.decoded(self.base/v.PAIR,v.canvas_size()),1):
            marker = screen[-v.BOTTOM+48,v.canvas_size()[0]//2+147]
            self.assertEqual(bool(marker[2]>190),i==50)
            self.assertEqual(bool(marker[1]>190),i==35)
            for x in (0,1280+v.GAP):
                red = screen[v.TOP+200,x+(330 if i>=50 else 430)]
                self.assertLess(int(red[0]),50)
                self.assertGreater(int(red[2]),190)
        page = (self.base/"play_shift50.html").read_text(encoding="utf8")
        self.assertIn("第 50 帧移位",page)
        self.assertIn("29.34 mm",page)
        self.assertEqual(page.count("<video "),1)
        for name in ("V057_shift50.mp4","V057_shift50_C.mp4","V057_shift50_R12.mp4"):
            self.assertIn(name,page)
            self.assertIn(name,result["sha256"])

    def test_displacements_are_individually_labeled(self):
        self.fixture(jump=29.92,offset=.04)
        with ZipFile(self.base/self.v.ARCHIVE) as z:
            meta = self.v.metadata(z)
        self.assertTrue(meta["measurements"]["C"]["post_step_within_tolerance"])
        self.assertIn("C 29.92 / R12 29.96",self.v.caption(meta))

    def test_wrong_step(self):
        self.fixture(step=26)
        with self.assertRaisesRegex(ValueError,"displacement"):
            self.v.export(self.base)

    def test_bad_receipt(self):
        self.fixture(corrupt=True)
        with self.assertRaisesRegex(ValueError,"Digest"):
            self.v.export(self.base)

    def test_wrong_recheck_time(self):
        self.fixture(trace=6)
        with self.assertRaisesRegex(ValueError,"recheck"):
            self.v.export(self.base)

    def test_not_completed(self):
        self.fixture(state="blocked")
        with self.assertRaisesRegex(ValueError,"Unsealed"):
            self.v.export(self.base)

    @unittest.skipUnless(shutil.which("node"), "Node.js required to exercise controls")
    def test_player_controls(self):
        with patch.object(self.v.h,"TOTAL",590):
            script = self.v.player("test").split("<script>")[1].split("</script>")[0]
        before = """
const assert=require("node:assert/strict"),el={};
const document={querySelector(id){return el[id]??={addEventListener(){},readyState:3,currentTime:0,
 pause(){this.paused=true},play(){this.paused=false}}},getElementById(id){return this.querySelector(id)}};
"""
        after = """
el.mark.onclick(); assert.equal(index()+1,49); assert.ok(v.paused);
el.next.onclick(); assert.equal(index()+1,50); assert.ok(v.paused);
el.prev.onclick(); assert.equal(index()+1,49);
el.replay.onclick(); assert.equal(index()+1,35); assert.equal(v.playbackRate,.25); assert.ok(!v.paused);
el.normal.onclick(); assert.equal(v.playbackRate,1);
"""
        subprocess.run(["node","-"],input=(before+script+after).encode(),check=True)
