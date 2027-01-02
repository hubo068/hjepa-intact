"""Verify the event timing without starting Isaac. No policy reads the event."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from importlib.util import find_spec

import shift_record as run


class TestDisplacement(unittest.TestCase):
    def test_trigger_before_step_26(self):
        actions = []
        entries = []
        sim = SimpleNamespace(unwrapped=object(),step=actions.append)
        def simulate(env,policy,folder):
            for n in range(590):
                env.step(n)
        def trigger(core):
            self.assertIs(core,sim.unwrapped)
            entries.append(len(actions))
            return run.EVENT
        with TemporaryDirectory() as temp, patch.object(run,"move",trigger):
            run.inject(sim,Path(temp),simulate,None)
            self.assertEqual(json.loads((Path(temp)/"shift.json").read_text()),run.EVENT)
        self.assertEqual(entries,[25])
        self.assertEqual(actions,list(range(590)))

    @unittest.skipUnless(find_spec("torch"),"CPU torch required")
    def test_only_red_position(self):
        import torch
        class Brick:
            def __init__(self):
                self.data = SimpleNamespace(root_pose_w=torch.tensor([[.12,-.22,.02,0.,0.,0.,1.]]))
            def write_root_pose_to_sim_index(self,*,root_pose,env_ids):
                self.pose = root_pose
                self.ids = env_ids
        red,green = Brick(),Brick()
        scene = SimpleNamespace(rigid_objects={"red_brick":red,"green_brick":green})
        r = run.move(SimpleNamespace(scene=scene,device="cpu",num_envs=1))
        self.assertEqual(red.ids.tolist(),[0])
        self.assertFalse(hasattr(green,"pose"))
        torch.testing.assert_close(red.pose-red.data.root_pose_w,torch.tensor([[0.,.03,0.,0.,0.,0.,0.]]))
        self.assertEqual(r["requested"],red.pose[0].tolist())
        self.assertEqual(r["before"],red.data.root_pose_w[0].tolist())

    def test_no_policy_hint(self):
        for stage,j in run.JOBS.items():
            self.assertEqual(j["seeds"],[182507980])
            self.assertEqual(j["packets"],118)
            self.assertEqual(j["variant"].lower(),stage)
            self.assertTrue(set(j).isdisjoint(run.EVENT))
        self.assertEqual(run.EVENT,dict(step=26,name="red_brick",delta_m=[0.,.03,0.]))
        self.assertEqual(run.JOBS["r12"]["training"],3072)
