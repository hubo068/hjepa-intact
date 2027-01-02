"""Test the exact episode boundary and preserve the earlier recording configuration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from shift50_record import early, main, EVENT, JOBS, KEY, SCHEDULE


class LateShift(unittest.TestCase):
    def test_after_49_completed_steps(self):
        steps, events = [], []
        sim = SimpleNamespace(unwrapped=object(),step=steps.append)

        def run():
            self.assertEqual(early.KEY,KEY)
            with TemporaryDirectory() as name:
                folder = Path(name)
                early.inject(sim,folder,lambda s,p,d: [s.step(i) for i in range(1,591)],None)
                self.assertEqual(json.loads((folder/"shift.json").read_bytes()),EVENT)

        def move(core):
            self.assertIs(core,sim.unwrapped)
            events.append(len(steps))
            return early.EVENT

        with patch.object(early,"main",run), patch.object(early,"move",move):
            main()
        self.assertEqual(steps,list(range(1,591)))
        self.assertEqual(events,[49])
        self.assertEqual(early.EVENT["step"],26)
        self.assertEqual(early.KEY,"v057_shift")

    def test_only_timing_changes(self):
        self.assertEqual(SCHEDULE,dict(early.SCHEDULE,step=50))
        self.assertEqual(EVENT,dict(step=50,name="red_brick",delta_m=[0.,.03,0.]))
        for job in JOBS.values():
            self.assertEqual(job["seeds"],[182507980])
            self.assertTrue(set(EVENT).isdisjoint(job))
        self.assertEqual(JOBS["r12"]["training"],3072)
