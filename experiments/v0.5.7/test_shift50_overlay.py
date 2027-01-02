"""Check synchronization of measured top views independently of the videos."""
from importlib.util import find_spec
import shutil
import subprocess
import unittest

from test_shift_review import scene


@unittest.skipUnless(all(find_spec(k) for k in ("av","cv2","PIL","scipy")), "Video dependencies")
class MeasuredOverlay(unittest.TestCase):
    def setUp(self):
        import shift50_overlay as view
        self.view = view
        data = scene()
        data["objects"][49:,1,1] = .03
        data["arm"][83:,8] = .01
        self.points = view.track(data["arm"],data["objects"][:,1])

    def test_indices(self):
        self.assertEqual(len(self.points),91)
        self.assertEqual(self.points[49-45][-1],0.)
        self.assertEqual(self.points[50-45][-1],30.)
        self.assertEqual(self.points[84-45][-1],20.)

    @unittest.skipUnless(shutil.which("node"),"Node.js")
    def test_toggle_and_sync(self):
        page = self.view.page("test",[self.points]*2)
        self.assertEqual(page.count("<video "),1)
        js = page.split("<script>")[1].split("</script>")[0]
        before = """
const assert = require("node:assert/strict"),el={},labels=[];
const ctx=new Proxy({fillText(s){labels.push(s)}},{get(t,k){return t[k]||(()=>{});}});
const document={querySelector(id){return el[id]??={addEventListener(){},readyState:3,
 currentTime:0,pause(){this.paused=true},play(){this.paused=false},setAttribute(){},getContext(){return ctx}};},
 getElementById(id){return this.querySelector(id)}};
"""
        after = """
show(43);assert.ok(mapView.hidden);
show(44);assert.ok(!mapView.hidden);
el.mark.onclick();assert.ok(labels.at(-1).includes("0.00 mm"));
el.next.onclick();assert.ok(labels.at(-1).includes("30.00 mm"));
show(83);assert.ok(labels.at(-1).includes("20.00 mm"));
mapButton.onclick();assert.ok(mapView.hidden);
mapButton.onclick();assert.ok(!mapView.hidden);
show(134);assert.ok(!mapView.hidden);
show(135);assert.ok(mapView.hidden);
"""
        subprocess.run(["node","-"],input=(before+js+after).encode(),check=True)
