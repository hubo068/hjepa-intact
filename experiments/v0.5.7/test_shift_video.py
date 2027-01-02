"""Synthetic recording and review of the synchronized 3 cm perturbation player."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile


@unittest.skipUnless(all(find_spec(x) for x in ("av","cv2","numpy","PIL")), "Video dependencies")
class ShiftVideo(unittest.TestCase):
    def setUp(self):
        import shift_video as v
        self.v = v
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        for obj,key,new in ((v.h,"TOTAL",10),(v,"STEP",6)):
            p = patch.object(obj,key,new)
            p.start()
            self.addCleanup(p.stop)
        for job in v.JOBS.values():
            p = patch.dict(job,packets=2)
            p.start()
            self.addCleanup(p.stop)

    def recording(self, event=6, delta=.03, seed=182507980, variant="R12", corrupt=False, status="done"):
        v = self.v
        with ZipFile(self.base/v.ARCHIVE,"x") as z:
            accepted = dict.fromkeys(("unit","pilot","fit","verify"),{})
            plan = json.dumps(dict(plan=dict(run_id=v.RUN))).encode()
            z.writestr("plan.json",plan)
            for i,(name,job) in enumerate(v.JOBS.items()):
                stage = name.lower()
                path = f"attempts/{stage}/1"
                hashes = {}
                accepted[stage] = dict(path=path,hashes=hashes)

                def save(file,data):
                    hashes[file] = sha256(data).hexdigest()
                    z.writestr(path+"/out/"+file,data)

                actual = dict(job,seeds=[seed],variant=variant) if i else job
                cfg = dict(job=actual,dt=1/v.h.FPS,task="sort_blocks")
                save("config.json",json.dumps(cfg).encode())
                shift = dict(step=event if i else v.STEP,name="red_brick",delta_m=[0.,delta if i else .03,0.])
                save("shift.json",json.dumps(shift).encode())
                for t in range(1,v.h.TOTAL+1):
                    image = v.np.full((720,1280,3),50+90*i+t*3,v.np.uint8)
                    x = 200 + int(t>=v.STEP)*100
                    image[150:250,x:x+100] = [30,30,150]
                    ok,data = v.cv2.imencode(".jpg",image)
                    self.assertTrue(ok)
                    save(f"front/{t:04d}.jpg",data.tobytes())
                if i and corrupt:
                    hashes["front/0006.jpg"] = "0"*64
            state = dict(run_id=v.RUN,status=status,accepted=accepted,plan_sha256=sha256(plan).hexdigest())
            z.writestr("state.json",json.dumps(state))

    def test_full_export(self):
        self.recording()
        v = self.v
        result = v.export(self.base)
        self.assertEqual(v.export(self.base),result)
        self.assertEqual(result["frames"],10)
        self.assertEqual(result["event_pts_s"],5/30)
        self.assertEqual(result["pair_size"],[2576,896])
        self.assertEqual(result["size"],[1280,720])
        self.assertEqual(set(result["sha256"]),{v.PAIR,*v.CLIPS.values()})
        self.assertTrue(result["pts_verified"])
        for label in ("left","right","C","R12"):
            self.assertEqual(result["changes"][label]["changed"],9)
            self.assertEqual(len(result["per_step_mae"][label]),10)
        frames = list(v.decoded(self.base/v.PAIR,v.canvas_size()))
        # The event marker illuminates for precisely one step. Outside the
        # decoration the positions and order of the two cameras are unchanged.
        for i,screen in enumerate(frames,1):
            marker = screen[-v.BOTTOM+48,v.canvas_size()[0]//2+147]
            self.assertEqual(bool(marker[2]>190),i==v.STEP)
            for offset in (0,1280+v.GAP):
                red = screen[v.TOP+200,offset+(350 if i>=v.STEP else 250)]
                self.assertLess(int(red[0]),60)
                self.assertGreater(int(red[2]),120)
        page = (self.base/"play_shift.html").read_text(encoding="utf8")
        self.assertIn("第 6 步前平移 3 厘米",page)
        self.assertEqual(page.count("<video "),1)
        self.assertIn('src="V057_shift.mp4"',page)

    def test_wrong_step(self):
        self.recording(event=5)
        with self.assertRaisesRegex(ValueError,"displacement"):
            self.v.export(self.base)

    def test_wrong_distance(self):
        self.recording(delta=.02)
        with self.assertRaisesRegex(ValueError,"displacement"):
            self.v.export(self.base)

    def test_wrong_seed(self):
        self.recording(seed=1)
        with self.assertRaisesRegex(ValueError,"layout"):
            self.v.export(self.base)

    def test_wrong_policy(self):
        self.recording(variant="C")
        with self.assertRaisesRegex(ValueError,"policy"):
            self.v.export(self.base)

    def test_incomplete(self):
        self.recording(status="running")
        with self.assertRaisesRegex(ValueError,"Unsealed"):
            self.v.export(self.base)

    def test_blocked_without_cpu_evidence(self):
        self.recording(status="blocked")
        with self.assertRaisesRegex(ValueError,"Unsealed audit"):
            self.v.export(self.base)

    def test_tamper(self):
        self.recording(corrupt=True)
        with self.assertRaisesRegex(ValueError,"Digest"):
            self.v.export(self.base)
        self.assertFalse((self.base/self.v.PAIR).exists())

    @unittest.skipUnless(shutil.which("node"), "Node.js required to exercise controls")
    def test_controls(self):
        with patch.object(self.v,"STEP",26), patch.object(self.v.h,"TOTAL",590):
            code = self.v.player().split("<script>")[1].split("</script>")[0]
        before = """
const assert = require('node:assert/strict');
const el = {};
const document = {querySelector(k){return el[k]??={addEventListener(){},readyState:3,
  currentTime:0,pause(){this.paused=true},play(){this.paused=false}};},
  getElementById(k){return this.querySelector(k)}};
"""
        after = """
el.prev.onclick(); assert.equal(index(),0);
el.mark.onclick(); assert.equal(index()+1,25); assert.ok(v.paused);
const draws=[];
el.detail.getContext=()=>({drawImage(...args){draws.push(args.slice(1))}});
el.zoom.setAttribute=()=>{};
el.zoom.onclick(); assert.equal(el.detail.hidden,false);
assert.deepEqual(draws,[[350,238,640,360,0,0,1280,720],[1646,238,640,360,1296,0,1280,720]]);
el.zoom.onclick(); assert.equal(el.detail.hidden,true); assert.equal(index()+1,25);
el.next.onclick(); assert.equal(index()+1,26); assert.ok(v.paused);
el.prev.onclick(); assert.equal(index()+1,25);
el.replay.onclick(); assert.equal(index()+1,11); assert.equal(v.playbackRate,.25); assert.ok(!v.paused);
el.half.onclick(); assert.equal(v.playbackRate,.5);
el.normal.onclick(); assert.equal(v.playbackRate,1);
v.currentTime=590/30; el.next.onclick(); assert.equal(index()+1,590);
"""
        subprocess.run(["node","-"],input=(before+code+after).encode(),check=True)
