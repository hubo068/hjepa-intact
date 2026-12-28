"""Actual JPEG, MsgPack and loopback WebSocket exchange. No simulated physics here."""
import base64
import unittest

import cv2
import msgpack
import msgpack_numpy
import numpy as np
from websockets.sync.client import connect

from bridge04 import ARMS, CAMERAS, METADATA, encode_response, eval_config, start


def request():
    views = {}
    for k, name in enumerate(CAMERAS):
        rgb = np.zeros((36, 64, 3), dtype=np.uint8)
        rgb[:, :, k] = 230
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("JPEG encode failed")
        views[name] = base64.b64encode(buf).decode("ascii")
    return dict(instruction="sort the blocks", views=views,
                state={arm: np.arange(i*7, i*7+7, dtype="float32") for i,arm in enumerate(ARMS)})


def exchange(client, req):
    client.send(msgpack.packb(req, default=msgpack_numpy.encode, use_bin_type=True))
    data = client.recv(timeout=5)
    return data if isinstance(data, str) else msgpack.unpackb(data, raw=False)


class Recorder:
    def __init__(self):
        self.observations = []
        self.resets = 0

    def reset(self):
        self.step_index = 0
        self.resets += 1

    def step(self, images, state):
        self.observations.append((images, state))
        self.step_index += 1
        return state[None,:] + self.step_index + np.arange(5, dtype=np.float32)[:,None]


class TestBridge(unittest.TestCase):
    def test_loopback_jpeg_and_reconnect(self):
        recorder = Recorder()
        with start(lambda: recorder) as port:
            for steps in ((1,2), (1,)):
                with connect(f"ws://127.0.0.1:{port}", compression=None) as client:
                    self.assertEqual(msgpack.unpackb(client.recv(timeout=5),raw=False), METADATA)
                    for step in steps:
                        out = exchange(client,request())
                        self.assertEqual(set(out),set(ARMS))
                        for i,key in enumerate(ARMS):
                            self.assertIsInstance(out[key],list)
                            self.assertEqual(np.shape(out[key]),(5,7))
                            np.testing.assert_array_equal(out[key],
                                step + np.arange(5)[:,None] + np.arange(7)[None,:] + i*7)
        self.assertEqual(recorder.resets,2)
        self.assertEqual(len(recorder.observations),3)
        for images,state in recorder.observations:
            self.assertEqual(state.dtype,np.float32)
            np.testing.assert_array_equal(state,np.arange(14))
            self.assertEqual(len(images),3)
            for idx,image in enumerate(images):
                self.assertEqual(image.dtype,np.uint8)
                self.assertEqual(image.shape,(36,64,3))
                np.testing.assert_allclose(image[5,5],np.eye(3)[idx]*230,atol=4)

    def test_bad_messages_do_not_advance_history(self):
        recorder = Recorder()
        with start(lambda: recorder) as port, connect(f"ws://127.0.0.1:{port}") as client:
            client.recv(timeout=5)
            for bad in (None,{},dict(state={},views={})):
                self.assertIsInstance(exchange(client,bad),str)
            bad = request()
            bad["views"]["camera_left"] = "bad!"
            self.assertIsInstance(exchange(client,bad),str)
            bad = request()
            bad["state"]["follow1_pos"][0] = np.nan
            self.assertIsInstance(exchange(client,bad),str)
            bad["state"]["follow1_pos"] = [0]*6
            self.assertIsInstance(exchange(client,bad),str)
            good = request()
            good["state"]["follow1_pos"] = list(range(7))
            self.assertEqual(exchange(client,good)["follow1_pos"][0][0],1.)
        self.assertEqual(len(recorder.observations),1)

    def test_action_validation_and_config(self):
        for bad in (np.zeros((1,14)),np.zeros((5,15)),np.full((5,14),np.inf)):
            with self.assertRaises(ValueError):
                encode_response(bad)
        cfg = eval_config()
        self.assertEqual(cfg["num_episodes"],1)
        pc = cfg["policy_config"]
        self.assertEqual(pc["action_horizon"],5)
        self.assertEqual(pc["action_chunk_length"],5)
        self.assertEqual(pc["interpolation_multiplier"],1)
        with self.assertRaises(ValueError):
            eval_config(episodes=2)
        with self.assertRaises(ValueError), start(Recorder,host="0.0.0.0"):
            pass
