"""Synthetic moving target with one deliberately stationary pair."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile


@unittest.skipUnless(all(find_spec(x) for x in ("av", "cv2", "numpy")), "Video dependencies")
class MovieTests(unittest.TestCase):
    def setUp(self):
        import hl_movie as video
        self.video = video
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        settings = patch.multiple(video, TOTAL=8, SIZE=(256,144))
        settings.start()
        self.addCleanup(settings.stop)

    def fixture(self, fault=None):
        v = self.video
        hashes = {}
        with ZipFile(self.base/(v.RUN+".zip"), "x") as z:
            for i in range(1, v.TOTAL+1):
                x = min(i,7)*25
                img = v.np.full((144,256,3), 160, v.np.uint8)
                img[10:95, x:x+16] = 25
                ok, data = v.cv2.imencode(".jpg", img)
                self.assertTrue(ok)
                name = f"front/{i:04d}.jpg"
                hashes[name] = sha256(data).hexdigest()
                if fault == "missing" and i == 5:
                    continue
                z.writestr(v.PREFIX+name, data.tobytes())
            if fault == "swapped":
                a, b = "front/0002.jpg", "front/0003.jpg"
                hashes[a], hashes[b] = hashes[b], hashes[a]
            z.writestr("state.json", json.dumps(dict(run_id=v.RUN, status="done",
                                                     accepted=dict(evaluate=dict(hashes=hashes)))))

    def test_movie_and_reopen(self):
        self.fixture()
        result = self.video.export(self.base)
        self.assertEqual(result["source_changes"]["repeated_at_steps"], [8])
        self.assertEqual(result["frames"], 8)
        self.assertEqual(result["duration_s"], 8/30)
        self.assertEqual(self.video.export(self.base), result)

    def test_missing_frame(self):
        self.fixture("missing")
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.video.export(self.base)
        self.assertFalse((self.base/"V057_C_full.mp4").exists())

    def test_swapped_hashes(self):
        self.fixture("swapped")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.video.export(self.base)
