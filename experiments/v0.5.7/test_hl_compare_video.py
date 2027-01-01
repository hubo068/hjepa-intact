"""Two synthetic cameras with different views and ten known frame times."""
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


@unittest.skipUnless(all(find_spec(x) for x in ("av", "cv2", "numpy", "PIL")), "Video dependencies")
class CompareTests(unittest.TestCase):
    def setUp(self):
        import hl_compare_video as video
        self.v = video
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        settings = patch.object(video.h, "TOTAL", 10)
        settings.start()
        self.addCleanup(settings.stop)

    def recordings(self, seed=42, variant="R12", corrupt=False):
        v = self.v
        for net, run in enumerate((v.h.RUN, v.NET)):
            with ZipFile(self.base/(v.RIGHT_ARCHIVE if net else run+".zip"), "x") as z:
                hashes = {}
                job = dict(task="sort_blocks", camera="camera_front", packets=2,
                           variant=variant if net else "C", seeds=[seed if net else 42])
                if net:
                    job["training"] = 3072
                cfg = json.dumps(dict(job=job, dt=1/30, task=job["task"])).encode()
                hashes["config.json"] = sha256(cfg).hexdigest()
                z.writestr(v.h.PREFIX+"config.json", cfg)
                for i in range(1,11):
                    img = v.np.full((720,1280,3), 60+net*100+i*3, v.np.uint8)
                    img[100:300, 100*i:100*i+100] = [130,220,150]
                    ok, data = v.cv2.imencode(".jpg", img)
                    self.assertTrue(ok)
                    name = f"front/{i:04d}.jpg"
                    hashes[name] = sha256(data).hexdigest()
                    z.writestr(v.h.PREFIX+name, data.tobytes())
                if net and corrupt:
                    hashes["front/0007.jpg"] = "0"*64
                z.writestr("state.json", json.dumps(dict(run_id=run, status="done",
                                                         accepted=dict(evaluate=dict(hashes=hashes)))))

    def test_sync(self):
        self.recordings()
        result = self.v.export(self.base)
        self.assertTrue(result["pts_verified"])
        self.assertEqual(result["frames"],10)
        self.assertEqual(result["pair_size"],[2576,864])
        self.assertEqual(result["network_size"],[1280,720])
        self.assertEqual(result["duration_s"],10/30)
        self.assertEqual(result["right"]["training"],3072)
        for label in ("left", "right", "network"):
            self.assertEqual(result["changes"][label]["changed"],9)
            self.assertEqual(len(result["per_step_mae"][label]),10)
        self.assertEqual(self.v.export(self.base),result)
        page = (self.base/"play_compare.html").read_text(encoding="utf8")
        self.assertIn('src="V057_compare.mp4"', page)
        self.assertEqual(page.count("<video "),1)

    def test_different_layout(self):
        self.recordings(seed=101)
        with self.assertRaisesRegex(ValueError,"layout"):
            self.v.export(self.base)

    def test_different_model(self):
        self.recordings(variant="R10")
        with self.assertRaisesRegex(ValueError,"Wrong network"):
            self.v.export(self.base)

    def test_missing_digest(self):
        self.recordings(corrupt=True)
        with self.assertRaisesRegex(ValueError,"Frame digest"):
            self.v.export(self.base)
        self.assertFalse((self.base/"V057_compare.mp4").exists())

    @unittest.skipUnless(shutil.which("node"), "Node.js required to exercise controls")
    def test_player(self):
        code = self.v.PLAYER.split("<script>")[1].split("</script>")[0]
        code = code.replace("__COUNT__", "590").replace("__FPS__", "30")
        before = """
const assert = require('node:assert/strict');
const el = {};
const document = {querySelector(k){return el[k]??={addEventListener(){},
  currentTime:0,pause(){this.paused=true},play(){this.paused=false}};},
  getElementById(k){return this.querySelector(k)}};
"""
        after = """
el.prev.onclick(); assert.equal(index(),0);
el.next.onclick(); assert.equal(index(),1); assert.ok(v.paused);
el.slow.onclick(); assert.equal(v.playbackRate,.5); assert.ok(!v.paused);
el.normal.onclick(); assert.equal(v.playbackRate,1);
for(const [id,frame] of [["red",60],["yellow",200],["green",340]]){
    el[id].onclick(); assert.equal(index(),frame); assert.ok(!v.paused);
    el.next.onclick(); assert.equal(index(),frame+1); assert.ok(v.paused);
}
v.currentTime=590/30; el.next.onclick();
assert.equal(index(),589); el.prev.onclick(); assert.equal(index(),588);
"""
        subprocess.run(["node","-"],input=(before+code+after).encode(),check=True)
