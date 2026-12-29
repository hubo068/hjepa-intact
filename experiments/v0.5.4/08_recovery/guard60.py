"""Causal handover clearance for a single sort_blocks episode.

Only the earlier *retry* can yield to the next colour. Its planned grasp
can be abandoned before closure, never by opening a hand in transport.
The outer symmetric projector remains authoritative. No task-clock edits.
"""
import numpy as np
from timing58 import tcp, line


def _retreat(old, home, k):
    # Five steps to gain height, then a smooth high crossing to the same
    # home. TCP interpolation preserves clearance when wrist pitch changes.
    if k >= 6:
        return np.tile(home, (5, 1))
    dest = home.copy()
    if k == 0:
        dest[:6] = old[:6]
        dest[2] += np.clip(-.050 - tcp(old)[2], 0., .100)
    else:
        dest[2] += .058 * min(1., (5-k) / 2.)
        if k < 5:
            # Build intermediate endpoint from current issued pose, so that
            # prior rate limiting cannot cause a discontinuous correction.
            dest = line(old, dest)[max(0, int(round(5/(6-k)))-1)].copy()
        dest[6] = home[6]
    return line(old, dest)


def _overpass(old, requested, other):
    """Raise only, with a bounded ramp led by the current five-step request."""
    x, y = tcp(requested), tcp(other)
    lateral = np.linalg.norm(x[:, :2] - y[:, :2], axis=1)
    near = lateral < .136
    floor = y[:, 2] + np.sqrt(np.maximum(.136**2 - lateral**2, 0.))
    z = np.where(near, np.maximum(x[:, 2], floor), x[:, 2])
    # Start raising before the closest approach, using this packet only.
    for j in range(3, -1, -1):
        z[j] = max(z[j], z[j+1] - .019)
    h = tcp(old)[2]
    for j in range(5):
        z[j] = max(x[j, 2], np.clip(z[j], h - .016, h + .021))
        h = z[j]
    out = requested.copy()
    out[:, 2] += np.maximum(0., z - x[:, 2])
    return out


def _gap(p):
    return float(np.min(np.linalg.norm(tcp(p[:, :7])-tcp(p[:, 7:]), axis=1)) * 1000.)


def _preview(last, proposed, sl, opp):
    """Check current-packet candidates through the *unchanged* harness.
    Only on a predicted stall, try short vertical/lateral yield motions.
    Keep the retry jaw, the untouched arm, and the outside checks intact.
    """
    from pick51 import project
    def penalty(p):
        _, events = project(last, p)
        return sum("separation" in ev or "boundary" in ev for ev in events)
    best = initial = penalty(proposed)
    if not initial:
        return proposed, 0, 0
    old = last[sl]
    away = tcp(old) - tcp(last[opp])
    away[2] = 0.
    norm = np.linalg.norm(away)
    if norm < 1.e-6:
        away = np.array([-1., 0., 0.])
    else:
        away /= norm
    keep = proposed
    for direction in ([0., 0., 1.], .8*away + [0., 0., .6], away):
        trial = proposed.copy()
        retry = trial[:, sl]
        retry[:, 3:6] = old[3:6]
        retry[:, :3] = old[:3] + .026*np.outer(np.arange(1, 6), direction)
        value = penalty(trial)
        if value < best:
            best, keep = value, trial
            if not best:
                break
    return keep, initial, best


class Guard60:
    """One instance per slot. Pass the unprojected packet to apply once."""
    def __init__(self, home):
        self.home = np.asarray(home, dtype=float).reshape(2, 7).copy()
        self.aborted = {}

    def apply(self, q, last, cmd, state, log):
        p = np.asarray(cmd)
        result = dict(changed=False, arm=None, c=None, mode="none", aborted=False,
                      target_gap_mm=None, min_request_mm=None, min_guarded_mm=None,
                      before=None, preview=None)
        # c0 owns the right arm only through q59. c1 ends before c2
        # finishes its first pickup. Never operate on a green-only retry.
        retries = {v["c"]: v for v in log.get("retries", [])}
        c = 0 if q < 60 else 1
        if c not in retries or q < 28*c + 28:
            return p, result
        retry = retries[c]
        k = retry["k"]
        n, m, back = retry["windows"]
        if k >= 4 + (n + m + back)//5:
            return p, result
        a = 1 - c
        sl, opp = slice(7*a, 7*a+7), slice(7*c, 7*c+7)
        last = np.asarray(last, dtype=float)
        old, measured = last[sl], np.asarray(state)[sl]
        result.update(arm=a, c=c, min_request_mm=_gap(p))
        other = next((x for x in log.get("active", []) if x["c"] == c+1), {})
        target = retry.get("target")
        # Only before closure, when both camera goals are known and the
        # neighbouring arm has actually started its nominal pickup.
        if target and "pick" in other:
            d = np.linalg.norm(np.asarray(target["tip"])[:2] - np.asarray(other["pick"])[:2])
            result["target_gap_mm"] = float(d*1000.)
            approach = {70: 20, 65: 15, 55: 10}[n]
            preclose = (k-4)*5 < approach+10
            if (d < .112 and preclose and old[6] >= 3.5 and measured[6] >= 3.2
                    and other.get("stage") in ("approach", "descend", "align")
                    and c+1 not in retries):
                self.aborted.setdefault(c, q)
        out = p.copy()
        proposal = p[:, sl]
        if c in self.aborted:
            result.update(aborted=True, mode="retreat", abort_q=int(self.aborted[c]))
            proposal = _retreat(old, self.home[a], q-self.aborted[c])
        # Avoid a false intervention on well-separated packets. Keep the
        # retreat above the incoming hand even if that hand changes direction.
        risk = result["min_request_mm"] < 136. or c in self.aborted
        if risk:
            raised = _overpass(old, proposal, p[:, opp])
            if c not in self.aborted and not np.array_equal(raised, proposal):
                result["mode"] = "raise"
            proposal = raised
        out[:, sl] = proposal
        if result["min_request_mm"] < 136. or _gap(last[None]) < 170. or _gap(out) < 136.:
            out, current, best = _preview(last, out, sl, opp)
            result["preview"] = dict(limits=current, selected=best)
            if best < current:
                result["mode"] = "guard"
        result.update(changed=not np.array_equal(out, p), min_guarded_mm=_gap(out))
        if result["changed"]:
            result["before"] = p[:, sl].tolist()
        return out, result
