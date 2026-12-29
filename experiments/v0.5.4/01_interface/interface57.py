"""V0.5.4 causal observations, command validation and offline-only audits.

Only History and check_packet belong in policy code. score_* and ContactEdges
require separate evaluation records and must never update History.
"""
from collections import deque
from collections.abc import Mapping
from numbers import Integral

import numpy as np


TASKS = {
    "sort_blocks": "Move the block onto the designated colored square",
    "fruits_to_basket": "Put the fruits into the basket",
    "buttons_contact": "Press the buttons in order",
}
ALIASES = {"put_blocks_to_color": "sort_blocks",
           "pick_fruits_into_basket": "fruits_to_basket",
           "press_button_in_order": "buttons_contact"}
VIEWS = ("front", "left", "right")
BUTTONS = ("green", "pink", "blue")
VOCAB = {
    "kind": {"block", "paper", "fruit", "basket", "button", "card", "hand",
             "distractor", "unknown"},
    "color": {"red", "green", "yellow", "blue", "pink", "unknown"},
    "predicate": {"near", "on", "inside", "holding", "moving_with", "released",
                  "retracted", "pressed", "unknown"},
    "event": {"grasp_seen", "lift_seen", "slip_seen", "release_seen", "placed_seen",
              "withdraw_seen", "press_seen", "button_release_seen", "occluded",
              "lost", "visible", "unknown"},
    "arm": {"left", "right", "L", "R", "unknown"},
}


def _task(task):
    name = ALIASES.get(task, task)
    if name not in TASKS:
        raise ValueError("unknown task or instruction supplied as task")
    return name


def _time(t):
    t = float(t)
    if not np.isfinite(t):
        raise ValueError("finite timestamp required")
    return t


def _vector(x, shape):
    x = np.asarray(x, dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"expected finite values with shape {shape}")
    return x.copy()


def check_packet(cmd, *, observed_at=None, issued_at=None, bounds=None):
    """Validate, without clipping, padding or converting reference frames."""
    a = _vector(cmd, (5, 14))
    if (observed_at is None) != (issued_at is None):
        raise ValueError("supply both timestamps or neither")
    if observed_at is not None and _time(issued_at) < _time(observed_at):
        raise ValueError("command predates observation")
    if bounds is not None:
        low, high = _vector(bounds, (2, 14))
        if np.any((a < low) | (a > high)):
            raise ValueError("command out of configured range")
    return a


def _views(values):
    out = {}
    for key, value in values.items():
        name = key.removeprefix("camera_")
        if name not in VIEWS or name in out:
            raise ValueError("unknown or duplicate camera")
        out[name] = value
    return out


def _records(items, kind, start, now):
    """Only perception-derived measurements/predicates, no free-form context."""
    fields = {
        "object": ("id", "kind", "color", "xy", "xyz", "box", "visible"),
        "relation": ("subject", "predicate", "object"),
        "event": ("subject", "event", "object", "arm"),
    }[kind]
    keys = set(fields) | {"t", "confidence", "valid"}
    out = []
    for item in items:
        if not isinstance(item, Mapping) or not set(item) <= keys:
            raise ValueError("unexpected perception fields")
        item = dict(item)
        t = item["t"] = _time(item["t"])
        if not start <= t <= now:
            raise ValueError("future or previous-episode perception")
        if any(name not in item for name in fields[:2]):
            raise ValueError("record missing identifier or type")
        for name in item.keys() & set(fields):
            if name in ("xy", "xyz", "box"):
                n = {"xy": 2, "xyz": 3, "box": 4}[name]
                item[name] = tuple(_vector(item[name], (n,)).tolist())
            elif name == "visible":
                if not isinstance(item[name], bool):
                    raise ValueError("invalid visibility")
            elif name in VOCAB:
                if not isinstance(item[name], str) or item[name] not in VOCAB[name]:
                    raise ValueError("unrecognized perception code")
            elif not (isinstance(item[name], Integral) and item[name] >= 0
                      or isinstance(item[name], str) and item[name] in VOCAB["arm"]):
                raise ValueError("expected a local object slot or arm id")
        if not isinstance(item.get("valid", True), bool):
            raise ValueError("invalid evidence mask")
        item["confidence"] = float(item.get("confidence", 1.0))
        if not 0 <= item["confidence"] <= 1:
            raise ValueError("confidence outside [0,1]")
        out.append(item)
    return tuple(out)


class History:
    """One instance per live slot. Times are measured seconds in one clock."""
    def __init__(self, task):
        self.task = _task(task)
        self.episode = None

    def reset(self, episode, *, start=None):
        if not isinstance(episode, (str, Integral)):
            raise ValueError("episode id required")
        self.episode = episode
        self.start = None if start is None else _time(start)
        self.last = None
        self.samples = deque(maxlen=6)
        self.stamps = {}
        self.events = {}

    def push(self, t, state, views, *, remaining_steps, objects=(), relations=(),
             events=(), valid=True, view_times=None, state_time=None, episode=None,
             executed=None, executed_at=None):
        if self.episode is None or (episode is not None and episode != self.episode):
            raise ValueError("reset this slot before starting an episode")
        t = _time(t)
        start = t if self.start is None else self.start
        if t < start or (self.last is not None and t <= self.last):
            raise ValueError("non-monotone time or missing reset")
        if not isinstance(remaining_steps, Integral) or remaining_steps < 0:
            raise ValueError("invalid remaining budget")
        if not isinstance(valid, (bool, np.bool_)):
            raise ValueError("invalid tick mask")
        if (executed is None) != (executed_at is None):
            raise ValueError("completed packet requires five execution timestamps")
        if executed is not None:
            times = _vector(executed_at, (5,))
            if (not valid or self.last is None or times[0] <= self.last
                    or times[-1] > t or np.any(np.diff(times) <= 0)):
                raise ValueError("expected a packet executed after the last observation by now")
            executed_at = tuple(times.tolist())
            executed = check_packet(executed)
            executed.setflags(write=False)
        views = _views(views)
        times = _views(view_times) if view_times is not None else None
        stamps = dict(self.stamps)

        def fresh(key, timestamp, value):
            if timestamp is None or value is None:
                return None, False
            stamp = _time(timestamp)
            if stamp > t:
                raise ValueError("future sensor sample")
            ok = bool(valid and stamp >= start and stamp > stamps.get(key, -np.inf))
            if ok:
                stamps[key] = stamp
            return stamp, ok

        stamp, state_ok = fresh("state", t if state_time is None else state_time, state)
        x = _vector(state, (14,)) if state_ok else None
        if x is not None:
            x.setflags(write=False)
        images, ts, ok = {}, {}, {}
        for key in VIEWS:
            ts[key], ok[key] = fresh(key, t if times is None else times.get(key), views.get(key))
            im = None
            if ok[key]:
                im = np.asarray(views[key])
                if im.ndim != 3 or im.shape[-1] != 3 or im.dtype != np.uint8 or not im.size:
                    raise ValueError("expected nonempty RGB uint8 HWC frame")
                im = im.copy()
                im.setflags(write=False)
            images[key] = im
        if not valid and (objects or relations or events):
            raise ValueError("invalid tick cannot add observations or events")
        obj = _records(objects, "object", start, t)
        rel = _records(relations, "relation", start, t)
        ev = _records(events, "event", start, t)
        new = []
        for event in ev:
            key = tuple(event.get(k) for k in ("t", "subject", "event", "object", "arm"))
            if event.get("valid", True) and key not in self.events:
                self.events[key] = event
                new.append(event)
        sample = dict(t=t, dt=None if self.last is None else t-self.last, valid=bool(valid),
                      reset=self.last is None, state=x, state_time=stamp, state_valid=state_ok,
                      executed=executed, executed_at=executed_at,
                      views=images, view_times=ts, view_valid=ok, remaining_steps=int(remaining_steps),
                      objects=obj, relations=rel, events=tuple(new))
        self.samples.append(sample)
        self.stamps, self.last, self.start = stamps, t, start
        # Isolate mutable metadata without copying the image history on every tick.
        frames = [None] * (6-len(self.samples))
        for row in self.samples:
            copy = row.copy()
            for k in ("views", "view_times", "view_valid"):
                copy[k] = row[k].copy()
            for k in ("objects", "relations", "events"):
                copy[k] = tuple(r.copy() for r in row[k])
            frames.append(copy)
        return dict(instruction=TASKS[self.task],
                    frames=tuple(frames), reset=sample["reset"], remaining_steps=int(remaining_steps),
                    timestamps=tuple(None if r is None else r["t"] for r in frames),
                    valid=tuple(bool(r and r["valid"]) for r in frames),
                    events=tuple(r.copy() for r in sorted(self.events.values(), key=lambda r:r["t"])))


# --------------------------------------------------------------------------
# Evaluation only. Unknown evidence is represented by None (JSON null).


def _all(values):
    values = list(values)
    if any(x is not None and not x for x in values):
        return False
    return True if values and None not in values else None


def _any(values):
    return None if (v := _all(None if x is None else not x for x in values)) is None else not v


def _binary(x, shape):
    if x is None:
        return np.full(shape, np.nan)
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.all(np.isnan(a) | (a == 0) | (a == 1)):
        raise ValueError(f"expected binary or missing values with shape {shape}")
    return a


def _flag(x):
    return None if np.isnan(x) else bool(x)


def _withdrawn(retracted, length):
    if retracted is None:
        return None
    a = np.asarray(retracted)
    if a.ndim == 0:
        return _flag(_binary(retracted, ()))
    if a.ndim == 2:
        if not length:
            return None
        a = _binary(a, (length, 2))[-1]
    else:
        a = _binary(a, (2,))
    return _all(map(_flag, a))


def withdrawal(arms, home, *, tolerance):
    """Per-hand final-position proxy. Input is measured EEF, not command."""
    x = np.asarray(arms, dtype=float)
    if x.ndim != 2 or x.shape[-1] != 14 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected measured [T,14] poses and positive tolerance in m")
    delta = (x - _vector(home, (14,))).reshape(len(x), 2, 7)[:, :, :3]
    distance = np.linalg.norm(delta, axis=-1)
    return np.where(np.isfinite(distance), distance <= tolerance, np.nan)


def score_placement(task, positions, goals, velocities, *, targets=None, released=None,
                    retracted=None, inside=None, stable_steps=5):
    """Reconstruct installed geometric checks and independent final-state checks."""
    task = _task(task)
    if task not in ("sort_blocks", "fruits_to_basket"):
        raise ValueError("not a placement task")
    fruit = task == "fruits_to_basket"
    if not isinstance(stable_steps, Integral) or stable_steps < 1:
        raise ValueError("positive stability window required")
    p = np.asarray(positions, dtype=float)
    if p.ndim != 3 or p.shape[2] != 3 or not p.size:
        raise ValueError("expected [T,N,3] positions")
    T, N, _ = p.shape
    g = np.asarray(goals, dtype=float)
    if g.shape not in ((3,), (N, 3), p.shape, (T, 1, 3)):
        raise ValueError("expected shared, per-object, or per-frame destinations")
    g = np.broadcast_to(g, p.shape)
    v = np.full_like(p, np.nan) if velocities is None else np.asarray(velocities, dtype=float)
    if v.shape != p.shape:
        raise ValueError("expected [T,N,3] linear velocities")
    mask = np.ones(N) if targets is None else _binary(targets, (N,))
    if np.isnan(mask).any() or not mask.any():
        raise ValueError("target identities required")
    ids, others = np.flatnonzero(mask), np.flatnonzero(mask == 0)
    if not fruit and len(others):
        raise ValueError("sort_blocks requires every recorded block as a target")
    release = _binary(released, (T, N))
    basket = _binary(inside, (T, N))
    tol = np.array([.14, .14, .12] if fruit else [.08, .12, .04])
    d = np.abs(p - g)
    near = np.where(np.isfinite(d).all(-1), (d < tol).all(-1), np.nan)
    speed = np.linalg.norm(v, axis=-1)
    slow = np.where(np.isfinite(speed), speed < .5, np.nan)

    def geometric(t, i):
        return _all((_flag(near[t,i]), _flag(slow[t,i])))

    official = [_all(geometric(t,i) for i in ids) for t in range(T)]
    stable, broken = [], []
    for i in ids:
        rel = [_all((geometric(t,i), _flag(release[t,i]),
                     _flag(basket[t,i]) if fruit else True)) for t in range(T)]
        tail = rel[-stable_steps:]
        stable.append(_all(tail + ([None] if T < stable_steps else [])))
        count, achieved, lost = 0, False, False
        for r in rel:
            count = count+1 if r else 0
            achieved |= count >= stable_steps
            lost |= achieved and r is False
        broken.append(lost if lost or None not in rel else None)

    stray = _any(_flag(basket[t,i]) for i in others for t in range(T)) if len(others) else False
    retreat = _withdrawn(retracted, T)
    target_ok = _all(stable)
    success = _all((target_ok, retreat, None if stray is None else not stray))
    return dict(official=official[-1], official_ever=_any(official), targets=ids.tolist(),
                per_target_position_ok=[_flag(near[-1,i]) for i in ids],
                per_target_speed_ok=[_flag(slow[-1,i]) for i in ids],
                per_target_released=[_flag(release[-1,i]) for i in ids],
                per_target_inside=[_flag(basket[-1,i]) for i in ids] if fruit else None,
                per_target_stable=stable, stable=target_ok, stable_steps=int(stable_steps),
                lost_after_stable=broken, non_target_entered=stray, retracted=retreat,
                success=success, unknown=success is None)


def _order(order, names):
    if order is None:
        return None
    order = list(order)
    if len(order) != len(names) or set(order) != set(names):
        raise ValueError("expected a permutation of the declared button ids")
    return order


class ContactEdges:
    """One independent evaluation stream, initially released at episode reset."""
    def __init__(self, names=BUTTONS, *, release_threshold=.5, trigger=False):
        self.names = list(names)
        if len(self.names) != 3 or len(set(self.names)) != 3:
            raise ValueError("provide three unique button ids in sensor column order")
        if not 0 <= release_threshold < 1:
            raise ValueError("release threshold must be below the onset threshold")
        self.release_threshold = float(release_threshold)
        self.trigger = trigger
        self.reset()

    def reset(self):
        self.held = np.zeros(3, bool)
        self.hit = np.zeros(3, bool)
        self.gaps = np.zeros(3, bool)
        self.events = []
        self.ambiguous = False
        self.overlap = False
        self.last = None
        self.n = 0

    def step(self, t, forces):
        t = _time(t)
        if self.last is not None and t <= self.last:
            raise ValueError("non-monotone contact timestamps")
        x = np.full(3, np.nan) if forces is None else np.asarray(forces, dtype=float)
        if self.trigger:
            x = _binary(x, (3,))
        elif x.shape == (3, 3):
            x = np.linalg.norm(x, axis=-1)
        if x.shape != (3,) or np.any(x < 0):
            raise ValueError("expected three force magnitudes or three force vectors")
        known = np.isfinite(x)
        self.gaps |= ~known
        down = known & (x > (.5 if self.trigger else 1.))
        self.hit |= down
        on = down & ~self.held
        off = known & self.held & (x <= (0 if self.trigger else self.release_threshold))
        self.ambiguous |= int(on.sum()) > 1
        self.held = (self.held | on) & ~off
        self.overlap |= int(self.held.sum()) > 1
        new = [dict(index=self.n, t=t, kind=kind, button=self.names[i])
               for kind, mask in (("release", off), ("press", on))
               for i in np.flatnonzero(mask)]
        self.events.extend(new)
        self.n += 1
        self.last = t
        return [r.copy() for r in new]

    def result(self, expected=None):
        expected = _order(expected, self.names)
        seq = [e["button"] for e in self.events if e["kind"] == "press"]
        repeats = [x for i, x in enumerate(seq) if x in seq[:i]]
        partial = not self.n or bool(self.gaps.any())
        unknown = partial or self.ambiguous
        missing = None if partial else [b for b in self.names if b not in seq]
        wrong = None
        if expected is not None and not unknown:
            # A skipped key with the remainder in order is a miss, not an inversion.
            ranks = [expected.index(x) for x in dict.fromkeys(seq)]
            wrong = ranks != sorted(ranks)
        official = _all(True if hit else (None if gap or not self.n else False)
                        for hit, gap in zip(self.hit, self.gaps))
        key = "trigger" if self.trigger else "contact"
        return {key+"_events": [e.copy() for e in self.events],
                key+"_order": seq, key+"_order_ok": None if wrong is None else seq == expected,
                key+"_released": None if partial else not bool(self.held.any()),
                key+"_ambiguous": self.ambiguous, key+"_gap": partial,
                key+"_overlap": self.overlap, key+"_missing": missing,
                key+"_wrong_order": wrong, key+"_repeats": repeats,
                **({} if self.trigger else {"official": official, "missing": missing,
                                            "wrong_order": wrong, "repeats": repeats})}


def score_buttons(forces, expected=None, *, names=BUTTONS, timestamps=None, triggers=None,
                  card_read=None, retracted=None, release_threshold=.5):
    """Keep force contacts, digital switches, card reading and withdrawal separate."""
    contact = ContactEdges(names, release_threshold=release_threshold)
    trigger = ContactEdges(names, trigger=True)
    names = contact.names
    expected = _order(expected, names)
    if timestamps is None:
        T = len(forces) if forces is not None else len(triggers) if triggers is not None else 0
        timestamps = range(T)  # ordinal indices only, never interpreted as seconds
        clock = "index"
    else:
        T = len(timestamps)
        clock = "measured"
    if any(x is not None and len(x) != T for x in (forces, triggers)):
        raise ValueError("contact, switch and clock arrays must be aligned")
    for i, t in enumerate(timestamps):
        contact.step(t, forces[i] if forces is not None else None)
        trigger.step(t, triggers[i] if triggers is not None else None)
    result = contact.result(expected)
    result.update(trigger.result(expected))
    card = None if expected is None or card_read is None else list(card_read) == expected
    retreat = _withdrawn(retracted, T)
    reasons = []
    if expected is None:
        reasons.append("expected_order")
    if card_read is None:
        reasons.append("card")
    for stream in ("contact", "trigger"):
        if result[stream+"_gap"]:
            reasons.append(stream+"_missing_data")
        if result[stream+"_ambiguous"]:
            reasons.append(stream+"_simultaneous")
    if retreat is None:
        reasons.append("retraction")
    success = None if reasons else bool(card and result["official"] and result["trigger_order_ok"]
                                      and result["trigger_released"] and not result["trigger_overlap"]
                                      and result["contact_released"] and retreat)
    result.update(expected=expected, clock=clock, card_ok=card, retracted=retreat,
                  success=success, unknown=bool(reasons), unknown_reasons=reasons)
    return result
