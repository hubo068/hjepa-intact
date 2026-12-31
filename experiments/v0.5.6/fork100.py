"""Counterfactual suffixes from a repeated causal prefix in V056 supplement III.

The split is a decision boundary. For example, switching at q=60 preserves
the first 300 physical steps; the other actor first commands step 301. There
is no handoff of truth, future frames or commands between the two rollouts.
"""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


SWITCH = {21: "red", 32: "yellow", 60: "green"}
MODELS = ("Full", "C101")
FIELDS = ("policy", "training", "dir", "key", "weights", "use")
OLD = "v056_dev98"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _spec(j):
    require(j["use"] == "one" and j["policy"] in MODELS, "unsupported actor")
    require(j["dir"] == "v056_fit97" and j["key"] == f'{j["policy"]}_{j["training"]}',
            "actor source mismatch")
    return {k: j[k] for k in FIELDS}


def split(j):
    """Validate routing independently of any deployment observations."""
    extra = set(j).intersection(("switch_q", "control", "prefix", "suffix"))
    if not extra:
        return None, _spec(j), None
    require(len(extra) == 4 and type(j["switch_q"]) is int and j["switch_q"] in SWITCH,
            "incomplete branch or invalid cut")
    before, after = _spec(j["prefix"]), _spec(j["suffix"])
    require(before["policy"] != after["policy"] and before["training"] == after["training"],
            "cross the actor only, holding the seed fixed")
    require(all(j[k] == after[k] for k in FIELDS if k != "policy"), "suffix mismatch")
    require(j["control"] != j["run"] and j["control"].isidentifier(), "invalid control")
    return j["switch_q"], before, after


class Actor:
    """Use the ordinary live98 actors. Their inputs include the actual issued history."""
    def __init__(self, j, device):
        from live98 import Actor as Single
        self.q, before, after = split(j)
        self.first = Single(before, device)
        self.last = Single(after, device) if after is not None else None
        self.traces = []

    def __call__(self, **x):
        q = 4 + len(self.traces)
        require(q < 118, "too many actor calls")
        actor = self.first if self.q is None or q < self.q else self.last
        result = actor(**x)
        self.traces.append(actor.traces[-1])
        self.ref = result[-1]
        return result

    def reference(self, ids, goals):
        return self.ref


def _load(j):
    from live98 import load_actor
    q, before, after = split(j)
    return q, load_actor(before), load_actor(after) if after is not None else None


def _replica(recheck, models, mode, obs, decision, raw, base):
    """Recompute and decode each side with its own actor, stats and real history."""
    q, before, after = models
    require(mode == "one", "queued actions not supported")
    if q is None:
        return recheck(before, mode, obs, decision, raw, base)
    cut = q - 4
    require(0 < cut < raw.shape[1], "cut outside audit window")
    parts = []
    for actor, section in ((before, slice(None, cut)), (after, slice(cut, None))):
        x = {k: v[:, section] for k, v in obs.items()}
        y = {k: v[:, section] for k, v in decision.items()}
        parts.append(recheck(actor, mode, x, y, raw[:, section], base[:, section]))
    return {k: max(p[k] for p in parts) for k in parts[0]}


def _read(record):
    """Authenticate and read only the files used to test prefix equality."""
    folder = Path("runs") / record["job"]

    def data(name):
        b = (folder / name).read_bytes()
        require(hashlib.sha256(b).hexdigest() == record["source"][name],
                f"changed {record['job']}/{name}")
        return b

    cfg = json.loads(data("config.json"))
    require(cfg["job"]["run"] == record["job"], "source identity")
    require(abs(cfg["dt"] - 1/30) < 1.e-7, "incorrect clock")
    with np.load(BytesIO(data("state.npz")), allow_pickle=False) as st:
        physical = {k: st[k] for k in ("arm", "objects", "links", "joints", "joint_target",
                                       "commands", "request")}
    with np.load(BytesIO(data("deployed.npz")), allow_pickle=False) as x:
        policy = {k: x[k] for k in ("robot", "prev", "ids", "skills", "goals", "views",
                                     "native", "raw", "affine")}
    return cfg, physical, policy


def _tracks(st, obs, q):
    """Return (first physical boundary, stride, samples) with time first.

    Pose and velocity are separate. Original logs store true linear velocity
    for each rigid body; joint and wrist rates are finite differences. Object
    quaternion increments are sign-aligned before differencing. The metric
    for this last channel is a quaternion derivative, not angular velocity.
    """
    t = 5*q
    n = st["arm"].shape[1]
    require(st["arm"].shape == (590, n, 14) and
            st["objects"].shape[:2] == (590, n) and st["objects"].shape[-1] == 10,
            "state dimensions")
    arm = st["arm"][:t].reshape(t, n, 2, 7)
    body = st["objects"][:t]
    xyz = arm[..., :3].astype(float)
    jaw = arm[..., 6].astype(float)
    quat = body[..., 3:7].astype(float)
    dot = np.sum(quat[1:]*quat[:-1], axis=-1, keepdims=True)
    dx = quat[1:] * np.where(dot < 0, -1., 1.) - quat[:-1]
    out = dict(wrist_m=(1, 1, xyz), wrist_euler=(1, 1, arm[..., 3:6]),
               jaw=(1, 1, jaw), wrist_mps=(2, 1, np.diff(xyz, axis=0)*30),
               jaw_rate=(2, 1, np.diff(jaw, axis=0)*30),
               object_m=(1, 1, body[..., :3]), object_quat=(1, 1, quat),
               object_mps=(1, 1, body[..., 7:10]), object_dquat=(2, 1, dx*30),
               joint_rate=(2, 1, np.diff(st["joints"][:t].astype(float), axis=0)*30))
    for k in ("links", "joints", "joint_target", "commands", "request"):
        require(st[k].shape[:2] == (590, n), k)
        out[k] = (1, 1, st[k][:t])
    require(obs["native"].shape[:2] == (570, n), "native actions")
    out["native"] = (21, 1, obs["native"][:t-20])
    for k in ("raw", "affine"):
        require(obs[k].shape == (n, 114, 5, 14), k)
        out[k] = (21, 1, obs[k][:, :q-4].reshape(n, t-20, 14).swapaxes(0, 1))
    # Current inputs are included. The differing action chosen on those
    # inputs and any state observed after the split must not affect matching.
    for k in INPUT:
        require(obs[k].shape[:2] == (n, 114), k)
        out[k] = (20, 5, obs[k][:, :q-4+1].swapaxes(0, 1))
    return out


INPUT = ("robot", "prev", "ids", "skills", "goals", "views")
STATE = ("wrist_m", "wrist_euler", "jaw", "wrist_mps", "jaw_rate", "object_m",
         "object_quat", "object_mps", "object_dquat", "joints", "joint_rate",
         "joint_target", "links")


def compare(j, reference, mixed):
    """Strict equality per layout, alongside magnitudes for *all* layouts."""
    q, before, after = split(j)
    require(q is not None, "expected a mixed job")
    cfg, st, x = reference
    new, branch, policy = mixed
    c = cfg["job"]
    require(new["job"] == j and c["run"] == j["control"] and
            split(c) == (None, before, None), "wrong continuous control")
    require(all(c[k] == j[k] for k in ("seeds", "anchor", "fork_sha", "state_sha", "tx_sha")),
            "different anchor or layout order")
    require(all(cfg[k] == new[k] for k in ("objects", "body", "joint", "home", "task")),
            "different scene or representation")
    a, b = _tracks(st, x, q), _tracks(branch, policy, q)
    n = len(j["seeds"])
    require(len(set(j["seeds"])) == n == st["arm"].shape[1], "layout count")
    rows = [dict(seed=l, first_step=None, first_fields=[], end={}, peak={}) for l in j["seeds"]]
    timeline = {}
    for k, (start, stride, v) in a.items():
        u = b[k][2]
        require(u.shape == v.shape and np.isfinite(u).all() and np.isfinite(v).all(),
                "nonfinite/mismatched " + k)
        # Maximum absolute component difference. Each sample compares the
        # same object, arm, joint, goal and DINO feature in the two runs.
        dif = np.abs(u.astype(float)-v.astype(float)).reshape(len(u), n, -1).max(axis=-1)
        peaks = dif.max(axis=0)
        changed = (dif > 0).argmax(axis=0)
        # Preserve chronology per channel without exporting the observations.
        worst = dif.max(axis=1)
        timeline[k] = [[start+stride*int(i), float(worst[i])] for i in np.flatnonzero(worst)]
        for i, row in enumerate(rows):
            row["end"][k] = float(dif[-1, i])
            row["peak"][k] = float(peaks[i])
            if peaks[i] > 0:
                first = start + stride * int(changed[i])
                if row["first_step"] is None or first < row["first_step"]:
                    row.update(first_step=first, first_fields=[k])
                elif row["first_step"] == first:
                    row["first_fields"].append(k)
    for row in rows:
        row.update(exact=row["first_step"] is None,
                   state_exact=not any(row["end"][k] for k in STATE),
                   input_exact=not any(row["end"][k] for k in INPUT))
    return dict(job=j["run"], control=j["control"], switch_q=q, color=SWITCH[q],
                prefix=before["policy"], suffix=after["policy"], training=j["training"],
                n=n, rows=rows, timeline=timeline,
                **{k: sum(row[k] for row in rows) for k in ("exact", "state_exact", "input_exact")})


def forks(jobs, records):
    """Reuse accepted 3072 control runs without spending another episode."""
    index = {b["job"]: b for b in records}
    require(len(index) == len(records) == len(jobs) and
            {j["run"] for j in jobs} == set(index), "branch records")
    external = {j["control"] for j in jobs if "control" in j} - set(index)
    if external:
        from confirm82 import artifact
        previous = artifact(OLD, "verify")["records"]
        for name in external:
            found = [b for b in previous if b["job"] == name]
            require(len(found) == 1, "missing previous control " + name)
            index[name] = found[0]
    controls, reports = {}, {}
    for j in jobs:
        if split(j)[0] is not None:
            name = j["control"]
            if name not in controls:
                controls[name] = _read(index[name])
            reports[j["run"]] = compare(j, controls[name], _read(index[j["run"]]))
    return reports


def replay(jobs):
    """CPU re-inference, independent physical scoring, then prefix matching."""
    import actor97
    import audit93
    import live93
    import robot92
    from functools import partial
    from measure96 import enrich
    audit = partial(_replica, audit93.replica)
    with patch.object(live93, "load_actor", _load), patch.object(robot92, "step92", actor97.step), \
         patch.object(audit93, "replica", audit):
        data = audit93.verify(jobs)
    enrich(data["records"])
    data["forks"] = forks(jobs, data["records"])
    return data
