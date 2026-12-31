"""Read-only checks of 10-slot, 590-step sort_blocks traces. Never used by HL."""
import hashlib
import json

import numpy as np


COLORS = ("red", "yellow", "green")
PAPERS = ("pink", "yellow", "green")
N = 10
WARM = 20
STEPS = 590


def _require(ok, cause):
    if not ok:
        raise ValueError(cause)


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tcp(hand):
    pitch, yaw = hand[:, 4], hand[:, 5]
    return hand[:, :3] + .154 * np.column_stack(
        (np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), -np.sin(pitch)))


def _center(block):
    # R(q) times a 20 mm vertical vector, scalar-last quaternion.
    q = block[:, 3:7].astype(float)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    _require((norms > 0).all(), "invalid block orientation")
    x, y, z, w = (q / norms).T
    return block[:, :3] + .020 * np.column_stack(
        (2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)))


def _transfer(held, gap, relative, distance):
    """Find the first qualifying transfer by a single chronological scan.

    A five-step stable proof starts the duration and progress clocks together.
    Even one missed hold clears both. Return one-based inclusive bounds.
    """
    first = start = None
    picked = False
    best = 0
    achieved = None
    for t in range(WARM, STEPS + 1):
        if t == STEPS or not held[t]:
            if achieved is not None:
                return [achieved+1, t], picked, best
            first = start = None
            continue
        if first is None:
            first = t
        best = max(best, t-first+1)
        picked |= best >= 15
        if start is None and t-first >= 4 and np.max(gap[t-4:t+1]) < 25.:
            diff = relative[t-4:t+1] - relative[t-4]
            if np.linalg.norm(diff, axis=1).max() <= 8.:
                start = t-4
                closest = distance[start:t+1].min()
        if start is not None:
            closest = min(closest, distance[t])
            if t-start+1 >= 30 and distance[start]-closest >= 20.:
                achieved = start
    return None, picked, best


def _physical(arm, obj, names, home):
    """Independent physical re-score, with no detector, success flag or stage clock."""
    delta = (arm[-10:] - home).reshape(10, 2, 7)[..., :3]
    returned = bool(np.all(np.linalg.norm(delta, axis=-1) <= .050))
    placed, intervals, picked, movement = {}, {}, {}, {}
    for k, color in enumerate(COLORS):
        block = obj[:, names.index(color + "_brick")]
        paper = obj[:, names.index(PAPERS[k] + "_paper")]
        hand = arm[:, :7] if k == 1 else arm[:, 7:]
        center = _center(block)
        relative = (center - _tcp(hand))*1000
        gap = np.linalg.norm(relative, axis=1)
        height = (center[:, 2] - center[19, 2])*1000
        distance = np.linalg.norm(center[:, :2]-paper[19, :2], axis=1)*1000
        closed = hand[:, 6] < 3.2
        held = (height >= 20.) & (gap < 40.) & closed
        interval, pickup, length = _transfer(held, gap, relative, distance)
        picked[color] = pickup
        intervals[color] = interval
        b = block[-25:, :3]
        drift = np.max(np.linalg.norm(b[:, None]-b[None, :], axis=-1))*1000
        placed[color] = bool(
            (np.abs(b-paper[-25:, :3]) < [.08, .12, .04]).all()
            and (np.linalg.norm(block[-25:, 7:10], axis=1) < .5).all()
            and drift <= 5. and (gap[-25:] >= 40.).all() and (hand[-25:, 6] > 4.).all())
        # Physical diagnostics for development only, never decision inputs.
        lo = 20 + 140*k
        closing = np.flatnonzero(closed[lo:lo+270] & ~closed[lo-1:lo+269])
        t = int(lo+closing[0]) if len(closing) else None
        movement[color] = dict(
            peak_mm=float(height[WARM:].max()), held_steps=length,
            final_gap_mm=float(distance[-1]), initial_gap_mm=float(distance[19]),
            close_step=None if t is None else t+1,
            close_xy_mm=None if t is None else float(np.linalg.norm(relative[t, :2])),
            close_z_mm=None if t is None else float(-relative[t, 2]))
    red, green = intervals["red"], intervals["green"]
    overlap = 0 if not red or not green else max(0, min(red[1], green[1])-max(red[0], green[0])+1)
    passed = returned and all(placed.values())
    return dict(home=returned, passed=passed, event=passed and all(intervals.values()) and not overlap,
                overlap_steps=overlap, placed=placed, intervals=intervals, picked=picked,
                movement=movement)


def _check(physical, scored):
    for key in ("home", "passed", "event", "overlap_steps"):
        _require(physical[key] == scored[key], "independent score disagrees: " + key)
    for color in COLORS:
        p = scored["pieces"][color]
        _require(physical["placed"][color] == p["passed"], "final pose: " + color)
        interval = physical["intervals"][color]
        _require(bool(interval) == p["event"] and (not interval or interval == p["event_interval"]),
                 "transfer evidence: " + color)


def _native(native, sent, base):
    """Native end-effector targets versus observed converter input, per slot."""
    from scipy.spatial.transform import Rotation

    a = native.reshape(len(sent), N, 2, 8).astype(float)
    b = sent.reshape(len(sent), N, 2, 7)
    error = a[..., :3] + base[:, :, None, :] - b[..., :3]
    pos = np.linalg.norm(error, axis=-1).max(axis=(0, 2))*1000.
    rotation = Rotation.from_quat(a[..., 3:7].reshape(-1, 4))
    expected = Rotation.from_euler("xyz", b[..., 3:6].reshape(-1, 3))
    angle = np.rad2deg((rotation*expected.inv()).magnitude()).reshape(-1, N, 2).max(axis=(0, 2))
    jaw = np.abs(a[..., 7]-b[..., 6]).max(axis=(0, 2))
    errors = np.column_stack((pos, angle, jaw))
    _require((errors < [.01, .001, .00001]).all(), "native action mismatch")
    return errors


def _panel(folder, seeds, steps):
    cfg = _read(folder/"config.json")
    job = cfg["job"]
    _require(len(set(seeds)) == len(seeds) == N and job["seeds"] == list(seeds), "root mismatch")
    _require(cfg["task"] == "sort_blocks" and cfg["body"][0] == "base"
             and abs(cfg["dt"] - 1/30) < 1.e-7 and cfg["limit"] == 600
             and job["packets"] * 5 == steps, "wrong task or clock")
    data = {}
    for file in ("state.npz", "tx62.npz"):
        with np.load(folder/file, allow_pickle=False) as archive:
            for key in archive.files:
                a = archive[key]
                _require(key not in data and a.shape[:2] == (steps, N) and np.isfinite(a).all(),
                         "missing or invalid time series: " + key)
                data[key] = a
    for key in ("arm", "commands", "request", "command_sent"):
        _require(data[key].shape == (steps, N, 14), "missing dual-arm samples: " + key)
    _require(not data["done"].any() and np.isin(data["success"], [0, 1]).all(), "reset or invalid hit")
    np.testing.assert_array_equal(data["commands"], data["command_sent"])
    error = _native(data["native_action"], data["command_sent"], data["links"][:, :, 0])
    return cfg, data, error


def _trace(folder, data, start):
    from pick51 import project

    targets = [[False] * 3 for _ in range(N)]
    dispatches = [[] for _ in range(N)]
    latency = [[] for _ in range(N)]
    steps = len(data["arm"])
    with (folder/"trace.jsonl").open(encoding="utf8") as stream:
        for q in range(steps//5):
            t = q*5
            for i in range(N):
                row = json.loads(next(stream))
                _require((row["q"], row["i"]) == (q, i), "trace order")
                expected = data["arm"][t-1, i] if t else start[i]
                np.testing.assert_allclose(row["obs"], expected, atol=1.e-6, rtol=0.)
                request = data["request"][t:t+5, i]
                if t >= WARM:
                    cmd, flags = project(data["command_sent"][t-1, i], request)
                else:
                    cmd, flags = request, []
                np.testing.assert_allclose(cmd, data["command_sent"][t:t+5, i], atol=1.e-7, rtol=0.)
                _require(row["safe"] == flags, "wrong safety attribution")
                if steps == STEPS:
                    meta = row["meta"]
                    if q in (4, 32, 60):
                        record = meta["dispatch"]
                        c = (q-4)//28
                        _require(record["q"] == q and record["color"] == c, "wrong dispatch")
                        targets[i][c] = record["pick"] is not None and record["paper"] is not None
                        dispatches[i].append(record)
                    else:
                        _require("dispatch" not in meta, "out-of-order dispatch")
                    v = meta["targets"]
                    _require(v == targets[i] and all(isinstance(x, bool) for x in v), "invalid targets")
                    if t >= WARM:
                        _require(np.isfinite(meta["us"]) and meta["us"] >= 0., "invalid latency")
                        latency[i].append(meta["us"])
        _require(not stream.read().strip(), "unexpected trace records")
    return targets, dispatches, latency


def capture(folder, seeds):
    """Validate and bind physical prefix plus the five three-view observations."""
    cfg, data, _ = _panel(folder, seeds, WARM)
    _require(cfg["job"]["mode"] == "capture", "wrong prefix type")
    _trace(folder, data, cfg["start"])
    images = hashlib.sha256()
    for q in range(5):
        for i in range(N):
            for k in range(3):
                raw = (folder/f"{i}_{q:03}_{k}.jpg").read_bytes()
                _require(raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9"), "invalid prefix image")
                images.update(hashlib.sha256(raw).digest())
    hashes = {k: _digest(folder/k) for k in (
        "config.json", "state.npz", "fork.npz", "tx62.npz", "trace.jsonl")}
    hashes["images"] = images.hexdigest()
    return hashes


def _coverage(request, sent, arm):
    mask = np.abs(request-sent).reshape(114, 5, 14) > 1.e-6
    changed = mask.any(-1)
    track = np.linalg.norm((arm-sent).reshape(-1, 2, 7)[..., :3], axis=-1)
    return dict(steps=570, total=int(mask.size), edits=int(mask.sum()), edit_steps=int(changed.sum()),
                edit_fifth=int(mask[:, 4].sum()), edit_fifth_steps=int(changed[:, 4].sum()),
                edit_axes=mask.sum((0, 1)).tolist(), wrist_gap_mm=float(track.mean()*1000.))


def inspect(folder, anchor, seeds):
    """Reject malformed panels. Preserve all physical failures in the denominator."""
    from score65 import score

    prefix, before, _ = _panel(anchor, seeds, WARM)
    cfg, data, error = _panel(folder, seeds, STEPS)
    j = cfg["job"]
    _require(j["anchor"] in (anchor.name, str(anchor)) and cfg["objects"] == prefix["objects"]
             and cfg["home"] == prefix["home"], "anchor mismatch")
    for key, file in (("state_sha", "state.npz"), ("fork_sha", "fork.npz"), ("tx_sha", "tx62.npz")):
        if key != "tx_sha" or key in j:
            _require(j[key] == _digest(anchor/file), "changed prefix: " + file)
    for key, x in before.items():
        np.testing.assert_array_equal(data[key][:WARM], x)
    errors = _read(folder/"restore.json")
    _require(errors and all(0. <= e <= .0001 for e in errors.values()), "restore failed")
    targets, dispatches, latency = _trace(folder, data, prefix["start"])
    rows = []
    for i, seed in enumerate(seeds):
        arm = data["arm"][:, i]
        obj = data["objects"][:, i]
        home = np.asarray(cfg["home"][i])
        truth = _physical(arm, obj, cfg["objects"], home)
        result = score(arm, obj, data["success"][:, i], cfg["objects"], home, targets[i])
        _check(truth, result)
        coverage = _coverage(data["request"][WARM:, i], data["command_sent"][WARM:, i], arm[WARM:])
        rows.append(dict(seed=int(seed), targets=targets[i], dispatch=dispatches[i],
                         latency_us=np.percentile(latency[i], [50, 95]).tolist(), picked=truth["picked"],
                         movement=truth["movement"], native_error=error[i].tolist(), **coverage, **result))
    json.dumps(rows, allow_nan=False)
    return rows
