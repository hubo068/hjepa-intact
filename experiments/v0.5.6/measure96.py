"""Read-only red-block diagnostics after independent physical scoring.

Steps count measured states from one, including the 20 settling steps.
Distances are millimetres. No simulator truth feeds the policy. A closure
crossing is a jaw signal, not evidence of successful pickup.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from score51 import _tcp
from trace87 import rising

TICKS = (35, 50, 65, 75, 85)
SETTLE = 20
PICK_END = 135
RED_END = 290
HOLD = 15


def _require(ok, label):
    if not ok:
        raise ValueError(label)


def _mm(v):
    return float(np.linalg.norm(v[:2]) * 1000.)


def _centers(block):
    from measure57 import xyz
    return xyz(block, .020)


def _red(arm, commands, center, raw, goals, target):
    """Right-arm physical samples and post-settle, pre-projection TCP outputs."""
    hand = _tcp(arm)
    rel = hand - center
    # Match auditbase62 exactly. Only a single contiguous run wholly inside
    # physical steps 21..135 counts. Never concatenate across a gap.
    held = ((np.linalg.norm(rel, axis=-1) < .040)
            & (center[:, 2] - center[SETTLE-1, 2] >= .020))
    streaks = np.flatnonzero(np.convolve(held[SETTLE:PICK_END], np.ones(HOLD, int),
                                         mode="valid") == HOLD)
    start = int(streaks[0])+SETTLE+1 if len(streaks) else None
    t = rising(arm[:, 6], SETTLE, RED_END)
    ticks = {str(k): dict(miss=_mm(rel[k-1]), dz=float(rel[k-1, 2]*1000.)) for k in TICKS}
    red = dict(ticks=ticks, target=target, pickup=start is not None, first_pickup=start,
               confirmed=start+HOLD-1 if start is not None else None,
               initial=_mm(goals[0]-center[SETTLE-1, :2]) if target else None,
               crossing=None, miss=None, vertical=None, offset=None, guard=None,
               track=None, stale=None)
    if t is not None:
        # Match trace87. Decode actual wrist commands into TCP, keeping the
        # network's original TCP coordinates in raw. Do not mix action frames.
        i = t-SETTLE
        predicted = raw[i, :2]
        sent = _tcp(commands[t:t+1])[0, :2]
        red.update(crossing=t+1, miss=_mm(rel[t]), vertical=float(rel[t, 2]*1000.),
                   guard=_mm(sent-predicted), track=_mm(hand[t, :2]-sent))
        if target:
            aim = goals[i//5]
            red.update(offset=_mm(predicted-aim), stale=_mm(aim-center[t, :2]))
    return red


def _batch(record):
    job = record["job"]
    _require(job and Path(job).name == job and job not in (".", ".."), "invalid job")
    directory = Path("runs")/job

    def payload(name):
        # Hash and decode exactly the same bytes. No second file pass or
        # extraction of the full vision cache, unlike two separate audits.
        data = (directory/name).read_bytes()
        _require(sha256(data).hexdigest() == record["source"][name], "digest mismatch "+name)
        return data

    cfg = json.loads(payload("config.json"))
    rows = record["rows"]
    j = cfg["job"]
    n = len(rows)
    _require(j["run"] == job and n == len(set(j["seeds"])) == 10
             and [r["seed"] for r in rows] == j["seeds"]
             and all((r["group"], r["training"]) == (j["policy"], j["training"]) for r in rows),
             "red row order or policy mismatch")
    with np.load(BytesIO(payload("state.npz")), allow_pickle=False) as z:
        arm, cmd = z["arm"], z["commands"]
        block = z["objects"][:, :, cfg["objects"].index("red_brick")]
    with np.load(BytesIO(payload("deployed.npz")), allow_pickle=False) as z:
        raw, goals, ids = z["raw"], z["goals"], z["ids"]
    _require(arm.shape == cmd.shape == (590, n, 14) and block.shape[:2] == (590, n)
             and block.ndim == 3 and block.shape[2] >= 7
             and raw.shape == (n, 114, 5, 14) and ids.shape == (n, 114, 2)
             and goals.shape == (n, 114, 2, 4), "unexpected record shape")
    _require(all(np.isfinite(a).all() for a in (arm, cmd, block, raw, goals, ids)),
             "nonfinite red trace")
    right = raw.reshape(n, 570, 14)[:, :, 7:]
    for index, row in enumerate(rows):
        target = bool(row["targets"][0])
        expected = np.arange(1, 55) if target else np.zeros(54)
        _require(np.array_equal(ids[index, :54, 1], expected), "red allocation mismatch")
        result = _red(arm[:, index, 7:], cmd[:, index, 7:], _centers(block[:, index]),
                      right[index], goals[index, :, 1, :2], target)
        _require(result["pickup"] == row["pieces"]["red"]["pickup"], "pickup mismatch")
        yield row, result


def enrich(records):
    """Attach red diagnostics to audited rows only after all shards pass."""
    _require(records and len({r["job"] for r in records}) == len(records),
             "empty or duplicate record")
    updates = [item for record in records for item in _batch(record)]
    for row, result in updates:
        row["red"] = result
    return records
