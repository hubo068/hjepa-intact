"""Synthetic paired recordings for the synchronized old/new C comparison."""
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


@unittest.skipUnless(all(find_spec(p) for p in ("av","cv2","numpy","PIL","scipy")),"Video dependencies")
class FollowVideo(unittest.TestCase):
    def setUp(self):
        import follow_video as v
        self.v = v
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def fixture(self,*,dy=29.4,step=50,state="done",frames=0,bad_state=False,
                offset=False,variant="C",corrupt=False,baseline="baseline",swapped=False,
                repeated=False,misreported=False):
        import cv2
        import numpy as np

        v = self.v
        run,target = v.RUN,v.ARCHIVE
        n = v.h.TOTAL
        plan = json.dumps(dict(plan=dict(run_id=run))).encode()
        stamp = sha256(plan).hexdigest()
        accepted,results = {},{}
        with ZipFile(self.base/target,"x") as z:
            z.writestr("plan.json",plan)
            z.writestr("events.json",b"[]")

            def record(key,files):
                path = f"attempts/{key}/1"
                hashes = {k:sha256(d).hexdigest() for k,d in files.items()}
                accepted[key] = dict(path=path,hashes=hashes)
                receipt = dict(plan=stamp,attempt=path,hashes=hashes,result="accepted")
                z.writestr(path+"/receipt.json",json.dumps(receipt))
                for name,data in files.items():
                    if key=="follow" and ((bad_state and name=="state.npz") or (corrupt and name=="front/0050.jpg")):
                        data += b"changed"
                    z.writestr(path+"/out/"+name,data)

            for stage in (baseline,"follow"):
                left = stage==baseline
                job = dict(variant="C" if left else variant,task="sort_blocks",camera="camera_front",
                           packets=n//5,seeds=[182507980])
                cfg = dict(objects=["red_brick"],task="sort_blocks",job=job,dt=1/v.h.FPS)
                arm = np.zeros((n,1,14))
                arm[:,0,7] = -.154
                if offset and not left:
                    arm[19,0,7] += .01
                objects = np.zeros((n,1,1,10))
                objects[:,:,0,6] = 1.
                at = 50 if left else step
                objects[at-1:,0,0,1] = (29.4 if left else dy)/1000
                event = dict(v.EVENT,step=at,before=objects[at-2,0,0,:7].tolist(),
                             requested=[0.,.03,0.,0.,0.,0.,1.])
                rows = [dict(q=q,meta=dict(recheck=dict(color=0)) if left or repeated
                             else dict(tracking=dict(step=q*5))) for q in range(n//5)]
                binary = BytesIO()
                np.savez(binary,arm=arm,objects=objects)
                files = {"config.json":json.dumps(cfg).encode(),"trace.jsonl":"\n".join(map(json.dumps,rows)).encode(),
                         "shift.json":json.dumps(event).encode(),"state.npz":binary.getvalue()}
                for t in range(1,frames+1):
                    img = np.full((720,1280,3),t+(45 if left else 125),np.uint8)
                    x = 600 if t < at else 480
                    img[280:400,x:x+120] = [10,25,225]
                    img[50:140,100:900] = [75,138,87]
                    files[f"front/{t:04d}.jpg"] = cv2.imencode(".jpg",img)[1].tobytes()
                record(stage,files)
                measured = 29.4 if left else dy + int(misreported)
                results[stage] = dict(disturbance=dict(command_mm=[0.,30.,0.],jump_mm=[0.,measured,0.],
                    post_step_within_tolerance=abs(measured-30.)<=.2,post_step_tolerance_mm=.2))
            if swapped:
                accepted["baseline"],accepted["follow"] = accepted["follow"],accepted["baseline"]
            audit = dict(plan=stamp,stage="verify",result=results)
            record("verify",{"result.json":json.dumps(audit).encode()})
            z.writestr("state.json",json.dumps(dict(run_id=run,status=state,accepted=accepted,
                                         events_sha256=sha256(b"[]").hexdigest(),plan_sha256=stamp)))

    def test_pair_with_measured_labels(self):
        v = self.v
        self.fixture(dy=29.46)
        with ZipFile(self.base/v.ARCHIVE) as z:
            meta,tracks = v.metadata(z)
        self.assertEqual(meta["measurements"]["C"]["stage"],"baseline")
        self.assertEqual(meta["measurements"]["new"]["stage"],"follow")
        self.assertEqual(meta["measurements"]["C"]["plan_sha256"],meta["measurements"]["new"]["plan_sha256"])
        self.assertIn("原 29.40 / 新 29.46",meta["caption"])
        self.assertEqual(tracks[1][50-45][-1],29.46)
        self.assertFalse(meta["measurements"]["C"]["post_step_within_tolerance"])

    def test_reject_invalid_inputs(self):
        for changes,message in [({"variant":"R12"},"Policy"),({"step":49},"shift"),
                                ({"bad_state":True},"Digest"),({"state":"running"},"Unsealed"),
                                ({"baseline":"c"},"Missing paired"),({"swapped":True},"Wrong receipt"),
                                ({"repeated":True},"New C tracking"),({"misreported":True},"Recorded disturbance"),
                                ({"offset":True},"Initial")]:
            with self.subTest(changes=changes):
                self.fixture(**changes)
                with self.assertRaisesRegex(ValueError,message):
                    self.v.export(self.base)
                (self.base/self.v.ARCHIVE).unlink()

    def test_short_movie(self):
        import numpy as np
        from hl_review import SKILLS
        v = self.v
        self.enterContext(patch.object(v.h,"TOTAL",55))
        self.enterContext(patch.object(v,"SAMPLES",(1,35,49,50,51,55)))
        original = v.overlay.track
        def padded(arm,brick):
            def pad(a):
                return np.concatenate((a,np.repeat(a[-1:],590-len(a),axis=0)))
            return original(pad(arm),pad(brick))
        self.enterContext(patch.object(v.overlay,"track",padded))
        if not (SKILLS/"deliverable-check/scripts/media_check.py").exists():
            self.enterContext(patch.object(v,"check"))
        self.fixture(frames=55)
        (self.base/"v057_shift50.zip").write_bytes(b"Old archives must not be opened")
        result = v.export(self.base)
        self.assertEqual(result["checks"],220)
        self.assertEqual(result["screenshots"],18)
        self.assertEqual(result["event_pts_s"],49/30)
        self.assertEqual(result["pair_size"],[2576,896])
        self.assertTrue(result["pts_verified"])
        self.assertEqual(result["frames"],55)
        for i,screen in enumerate(v.decoded(self.base/v.PAIR,v.canvas_size()),1):
            if i in (49,50):
                self.assertGreater(int(screen[310,1296+50,0])-int(screen[310,50,0]),65)
                for x in (0,1296):
                    color = screen[340+v.TOP,x+(525 if i==50 else 650)]
                    self.assertGreater(int(color[2]),185)
                    self.assertLess(int(color[1]),50)
        page = (self.base/v.PLAYER).read_text(encoding="utf8")
        self.assertIn("每 5 帧复查 · 新旧 C 对照",page)
        self.assertEqual(page.count("<video "),1)
        self.assertNotIn("R12",page)
        self.assertIn("29.40 mm",page)
        self.assertEqual(result["player_sha256"],sha256(page.encode()).hexdigest())
        self.assertEqual(v.video.TITLES[0],"纯启发式 C")

    def test_corrupt_frame(self):
        v = self.v
        self.enterContext(patch.object(v.h,"TOTAL",50))
        self.fixture(frames=50,corrupt=True)
        with ZipFile(self.base/v.ARCHIVE) as z:
            with self.assertRaisesRegex(ValueError,"Digest mismatch"):
                for _ in v.pair_frames(z):
                    pass

    @unittest.skipUnless(shutil.which("node"), "Node.js")
    def test_controls(self):
        side = [[0,0,0,0,0] for _ in range(91)]
        side[5] = [0,30,0,0,30]
        page = self.v.player("test",[side,side])
        code = page.split("<script>")[1].split("</script>")[0]
        before = """
const assert=require("node:assert/strict"),el={},labels=[];
const ctx=new Proxy({fillText(s){labels.push(s)}},{get(t,k){return t[k]??(()=>{});}});
const document={querySelector(id){return el[id]??={addEventListener(){},readyState:3,
 currentTime:0,pause(){this.paused=true},play(){this.paused=false},setAttribute(){},getContext(){return ctx}};},
 getElementById(id){return this.querySelector(id)}};
"""
        after = """
el.mark.onclick();assert.equal(index()+1,49);
el.next.onclick();assert.equal(index()+1,50);assert.ok(labels.at(-1).includes("30.00 mm"));
mapButton.onclick();assert.ok(mapView.hidden);
mapButton.onclick();assert.ok(!mapView.hidden);
el.zoom.onclick();assert.equal(index()+1,50);
el.replay.onclick();assert.equal(index()+1,35);assert.equal(v.playbackRate,.25);
el.normal.onclick();assert.equal(v.playbackRate,1);
"""
        subprocess.run(["node","-"],input=(before+code+after).encode(),check=True)
