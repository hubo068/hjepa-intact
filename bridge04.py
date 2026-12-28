"""Loopback-only ManipArena-Sim bimanual bridge. One episode per connection.

The caller maps grippers/poses and provides a controller factory. No dummy action
is emitted on errors. The official client pads short responses to action_horizon
and doesn't send an episode-reset message, so start with eval_config() below.
"""
import base64
import logging
from contextlib import contextmanager
from threading import Thread

import cv2
import numpy as np
from msgpack import packb, unpackb
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve as websocket_serve

METADATA = dict(control_mode="end_pose", action_horizon=5, state_dim=14,
                state_dim_per_arm=7, protocol_version="2.0")
CAMERAS = ("camera_front", "camera_left", "camera_right")
ARMS = ("follow1_pos", "follow2_pos")


def eval_config(port=8000, episodes=1, max_steps=800):
    """Return a mapping for yaml.safe_dump or json.dump. Reconnect between episodes."""
    if episodes != 1:
        raise ValueError("Use one process/connection per episode or add explicit reconnects")
    if not 1 <= port <= 65535 or max_steps < 1:
        raise ValueError("Invalid port or step budget")
    return dict(enable_cameras=True, enable_recording=False, num_envs=1,
                num_episodes=episodes, max_steps=max_steps,
                policy_config=dict(model_address="127.0.0.1", model_port=port,
                    instruction="sort the blocks", action_horizon=5, action_chunk_length=5,
                    interpolation_multiplier=1, ee_pose_normalize=True, pos_gain=1., rot_gain=1.))


def _arm(value):
    # Decode only numeric 7-vectors from msgpack_numpy. Do not unpickle object dtypes.
    if isinstance(value, dict):
        if (value.get(b"nd") is not True or value.get(b"shape") != [7]
                or value.get(b"type") not in ("<f4", "<f8", ">f4", ">f8")
                or not isinstance(value.get(b"data"), bytes)):
            raise ValueError("Expected a packed 7D float vector")
        value = np.frombuffer(value[b"data"], dtype=value[b"type"])
    a = np.asarray(value)
    if a.shape != (7,) or a.dtype.kind not in "fiu":
        raise ValueError("Expected a 7D numeric arm state")
    a = a.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite state")
    return a


def _rgb(value):
    if not isinstance(value, (str, bytes)):
        raise ValueError("Expected base64 JPEG")
    jpg = base64.b64decode(value, validate=True)
    if not jpg.startswith(b"\xff\xd8"):
        raise ValueError("Expected JPEG")
    bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("JPEG decoding failed")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_request(message):
    if not isinstance(message, bytes):
        raise ValueError("Expected binary MsgPack")
    req = unpackb(message, raw=False)
    if (not isinstance(req, dict) or not isinstance(req.get("state"), dict)
            or not isinstance(req.get("views"), dict)
            or not isinstance(req.get("instruction", ""), str)):
        raise ValueError("Invalid observation")
    state = np.concatenate([_arm(req["state"][arm]) for arm in ARMS])
    return [_rgb(req["views"][camera]) for camera in CAMERAS], state


def encode_response(actions):
    raw = np.asarray(actions)
    if raw.shape != (5, 14) or raw.dtype.kind not in "fiu":
        raise ValueError("Expected a 5x14 numeric action block")
    a = raw.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite action")
    return packb(dict(follow1_pos=a[:, :7].tolist(), follow2_pos=a[:, 7:].tolist()),
                 use_bin_type=True)


def _server(make_controller, host, port):
    if host != "127.0.0.1":
        raise ValueError("The simulation bridge only binds to 127.0.0.1")

    def handle(conn):
        try:
            conn.send(packb(METADATA, use_bin_type=True))
            controller = make_controller()
            controller.reset()
            for message in conn:
                try:
                    images, state = decode_request(message)
                except (ValueError, KeyError, TypeError, OverflowError, cv2.error) as exc:
                    conn.send(f"Invalid observation: {exc}")
                    continue
                conn.send(encode_response(controller.step(images, state)))
        except ConnectionClosed:
            return
        except Exception:
            # The controller may have partially updated its history. Force a new episode.
            logging.exception("Simulation inference failed")
            try:
                conn.send("Inference failed. Reconnect to reset.")
                conn.close(code=1011)
            except ConnectionClosed:
                pass

    return websocket_serve(handle, host, port, compression=None, max_size=12 * 1024**2,
                           close_timeout=2)


def serve(make_controller, host="127.0.0.1", port=8000):
    with _server(make_controller, host, port) as server:
        print(f"ManipArena-Sim ws://{host}:{server.socket.getsockname()[1]}", flush=True)
        server.serve_forever()


@contextmanager
def start(make_controller, host="127.0.0.1", port=0):
    """Start a temporary bridge for protocol checks and yield the actual TCP port."""
    server = _server(make_controller, host, port)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.socket.getsockname()[1]
    finally:
        server.shutdown()
        thread.join(timeout=5)
