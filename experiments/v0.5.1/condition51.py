"""Causal V0.5.1 deployment inputs. One Stream per environment and episode.

The input is the measured 14-vector in the demonstration convention, not
state-normalized and not an action. The 40-vector is in scene04 / phase04
order. The clock is in seconds. No actions or future observations are read.
"""
from collections import deque

import numpy as np

from phase04 import ARMS, COLORS, STAGES, CLOSE, OPEN


def _field(value, shape):
    # Accept numpy arrays, lists or a single tensor from a portable checkpoint.
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    vec = np.asarray(value, dtype=np.float32)
    if vec.shape != shape or not np.isfinite(vec).all():
        raise ValueError(f"expected finite {shape}, got {vec.shape}")
    return vec.copy()


def _id(value, scores, names):
    if value is None:
        return int(scores.argmax()) if scores.sum() > 0 else -1
    if isinstance(value, str):
        value = names.index(value)
    if not isinstance(value, (int, np.integer)) or not -1 <= value < len(names):
        raise ValueError((value, names))
    return int(value)


class Stream:
    """Four 250 ms lags, irrespective of the observation frequency."""

    def __init__(self, norm):
        self.sm, self.ss, self.am, self.std = (
            _field(norm[k][s], (14,)) for k in ("state", "action") for s in ("mean", "std"))
        if min(self.ss.min(), self.std.min()) <= 0:
            raise ValueError("nonpositive normalization scale")
        self.reset()

    def reset(self):
        self.rows = deque()

    def step(self, state, signal, time, arm=None, color=None, skill=None):
        t = float(time)
        if not np.isfinite(t) or (self.rows and t <= self.rows[-1]["t"]):
            raise ValueError("clock did not advance, reset on episode boundary")
        obs = _field(state, (14,))
        sig = _field(signal, (40,))
        z = (obs-self.sm)/self.ss
        # Match policy.Frames.anchor exactly, including its float32 round trip.
        physical = z*self.ss+self.sm
        rec = dict(t=t, z=z, anchor=(physical-self.am)/self.std,
                   jaw=physical[[6, 13]], sig=sig)
        rec.update(self._intent(rec, arm, color, skill, self.rows[-1] if self.rows else None))
        self.rows.append(rec)
        # Keep an extra observation to bracket the oldest interpolation time.
        while len(self.rows) > 2 and self.rows[1]["t"] < t-1.-1e-8:
            self.rows.popleft()
        return self._read(rec)

    @staticmethod
    def _intent(rec, arm, color, skill, prior):
        s = rec["sig"]
        a = _id(arm, s[34:36], ARMS)
        c = _id(color, s[31:34], COLORS)
        k = _id(skill, s[24:31], (*STAGES, "unknown"))
        k = 7 if k < 0 else k
        start = rec["t"]
        if prior is not None and (a, k) == (prior["arm"], prior["skill"]):
            start = prior["start"]
        return dict(arm=a, color=c, skill=k, start=start)

    def override(self, arm=None, color=None, skill=None):
        """Re-bind only supplied fields at the current time, without committing."""
        if not self.rows:
            raise ValueError("observe at least one frame")
        rec = self.rows[-1].copy()
        rec.update(self._intent(rec, rec["arm"] if arm is None else arm,
                               rec["color"] if color is None else color,
                               rec["skill"] if skill is None else skill,
                               self.rows[-2] if len(self.rows) > 1 else None))
        return self._read(rec)

    def _read(self, rec):
        t, a, c, k = (rec[name] for name in ("t", "arm", "color", "skill"))
        x = np.zeros(149, dtype=np.float32)
        x[:24] = rec["sig"][:24]
        history = x[24:84].reshape(4, 15)
        phases = x[84:116].reshape(4, 8)
        anchor = rec["anchor"]
        old = anchor
        for j in range(4):
            when = t-(4-j)*.25
            before = -1
            for i, row in enumerate(self.rows):
                if row["t"] <= when+1e-8:
                    before = i
                else:
                    break
            if before < 0:
                continue
            lo = self.rows[before]
            z, endpoint = lo["z"], lo["anchor"]
            if when-lo["t"] > 1e-8:
                hi = self.rows[before+1]
                f = np.float32((when-lo["t"])/(hi["t"]-lo["t"]))
                z = z+f*(hi["z"]-z)
                endpoint = endpoint+f*(hi["anchor"]-endpoint)
            history[j, :14] = z-rec["z"]
            history[j, 14] = 1.
            phases[j, lo["skill"]] = 1.
            if j == 3:
                old = endpoint
        # Same five interpolation points as observe.motion.
        f = np.arange(1, 6, dtype=np.float32)[:, None]/5
        prev = np.where(f < .5, old+f*(anchor-old), anchor-(1.-f)*(anchor-old))
        task = x[116:138]
        if c >= 0:
            task[c] = 1.
            b, p = x[:18].reshape(3, 2, 3)[c]
            task[9:12], task[12:15] = b, p
            task[15:17] = (p[:2]-b[:2])*(b[2]*p[2])
            task[20] = 1.
        if a >= 0:
            task[3+a] = 1.
            g = rec["jaw"][a]
            task[5] = g
            status = 1 if g >= np.float32(CLOSE) else 0 if g <= np.float32(OPEN) else 2
            task[6+status] = 1.
            task[21] = 1.
        # Evidence remains measured even when a command overrides the goal.
        task[17:20] = rec["sig"][37:40]
        x[138+k] = 1.
        if k != 7:
            x[146+int(k in (1, 2, 3, 4))] = 1.
        x[148] = min((t-rec["start"])/5., 1.)
        return dict(zstate=rec["z"].copy(), anchor=anchor.copy(), prev=prev, x=x)
