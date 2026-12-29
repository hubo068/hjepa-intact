"""Offline kinematic evidence for 590-step sort_blocks. Never import into policy.

All public steps are one-based, closed intervals. Distances are millimetres.
Only the diagnostics use the old lift/carry windows. The event test scans the
entire post-settle trajectory, without reading skill names or a release clock.
"""
import numpy as np


def _runs(mask):
    """Half-open runs in a Boolean sequence. Even one false sample splits a run."""
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in ends.reshape(-1, 2)]


def _proof(rel, strong):
    """As in obscheck59, certify a stable lift only at the fifth observation."""
    spans = np.lib.stride_tricks.sliding_window_view(rel, 5, axis=0)
    jitter = np.linalg.norm(spans - spans[:, :, :1], axis=1).max(axis=1)
    five = np.convolve(strong.astype(int), np.ones(5, int), "valid") == 5
    return np.r_[np.zeros(4, bool), five & (jitter <= 8.)]


def _event(rel, held, strong, distance):
    """Find one coherent grasp and goalward movement, independent of the schedule.

    The first five certified observations count toward the 30 steps. Progress
    is measured from their start to a later sample within the *same* run.
    The goal is the settled paper XY, so moving the paper earns no progress.
    """
    proof = _proof(rel, strong)
    result = dict(event=False, event_steps=0, event_interval=None, progress_mm=0.)
    for lo, hi in _runs(held):
        stamps = np.flatnonzero(proof[lo:hi])
        if not len(stamps):
            continue
        start = lo + int(stamps[0]) - 4
        if start < lo:
            raise ValueError("lift proof crosses a non-held sample")
        progress = float(distance[start] - distance[start:hi].min())
        complete = hi-start >= 30 and progress >= 20.
        if complete or hi-start > result["event_steps"]:
            result = dict(event=complete, event_steps=hi-start,
                          event_interval=[start+1, hi], progress_mm=progress)
        if complete:
            break
    return result


def _diagnose(rel, z, gap, jaw, first):
    """Original lift through end of carry only. No normal placement or retreat.

    Distinguish loss with closed fingers from separation following an opening.
    The first loss invalidates prior lift proof. A new grip can certify a new
    attempt, but cannot undo a historical dip or validate an earlier failure.
    """
    closed = jaw < 3.2
    hand = z - rel[:, 2]
    raised = (z >= 20.) & (gap < 40.)
    proof = _proof(rel, raised & closed & (gap < 25.))
    first_proof = first_separation = first_slip = first_dip = None
    peak = None
    drop = 0.
    low = (z < 20.) & (gap < 25.) & closed
    active = False
    remained_closed = False
    for i in range(len(z)):
        if proof[i]:
            if first_proof is None:
                first_proof = first+i
            active = remained_closed = True
            if peak is None or z[i] > z[peak]:
                peak = i
        if not active:
            continue
        if not closed[i]:
            remained_closed = False
        if gap[i] >= 40. or not closed[i]:
            peak = None
        if i >= 2 and (gap[i-2:i+1] >= 40.).all():
            if first_separation is None:
                first_separation = first+i
            if remained_closed and first_slip is None:
                first_slip = first+i
            active = False
        elif peak is not None:
            fall = float(z[peak] - z[i])
            drop = max(drop, fall)
            if (first_dip is None and low[i-2:i+1].all() and fall >= 15.
                    and hand[peak]-hand[i] >= 15.):
                first_dip = first+i

    # Failure to establish evidence alone does not imply an empty grasp.
    empty = (first_proof is None and not raised.any() and
             any(b-a >= 3 for a,b in _runs(closed & (gap >= 40.) & (hand >= 20.))))
    flags = dict(slip=first_slip is not None, separated=first_separation is not None,
                 dip=first_dip is not None, empty=bool(empty))
    terminal = "held" if active and (raised & closed)[-3:].all() else "unknown"
    status = next((name for name, flag in flags.items() if flag), terminal)
    return dict(**flags, status=status, first_proof=first_proof, first_slip=first_slip,
                first_separation=first_separation, first_dip=first_dip,
                peak_mm=float(z.max()), drop_mm=drop if first_proof is not None else None)


def _overlap(red, green):
    """Count overlapping samples of two accepted transfers by the right hand."""
    if not (red["event"] and green["event"]):
        return 0
    a, b = red["event_interval"]
    c, d = green["event_interval"]
    return max(0, min(b,d) - max(a,c) + 1)


def score(arm, obj, success, names, home, target):
    """Preserve auditbase62 scores and add bridge and event at both levels.

    Per-piece bridge and event indicate motion evidence only. Top-level bridge
    requires the original strict pass. Top-level event requires final placement,
    release and withdrawal, plus one physical transfer per color. Overlapping
    right-arm evidence for red and green cannot certify two distinct transfers.
    """
    import auditbase62 as old
    from motion64 import length, xyz, _tcp

    arm, obj, success, home, target = map(np.asarray, (arm, obj, success, home, target))
    names = list(names)
    if (arm.shape != (590,14) or home.shape != (14,) or obj.ndim != 3
            or obj.shape[:2] != (590,len(names)) or obj.shape[2] < 10
            or len(set(names)) != len(names) or success.shape not in ((590,), (590,1))
            or target.shape != (3,) or not np.isin(target, (0,1)).all()
            or not np.isin(success, (0,1)).all()
            or not all(np.isfinite(v).all() for v in (arm, obj, home))):
        raise ValueError("invalid episode or missing physical samples")
    result = old.score(arm, obj, success, names, home, target.astype(bool).tolist())
    for c, color in enumerate(old.COLORS):
        piece = result["pieces"][color]
        block = xyz(obj[:,names.index(color+"_brick")], .020)
        goal = obj[19,names.index(old.PAPERS[c]+"_paper"),:2]
        hand = arm[:,:7] if c == 1 else arm[:,7:]
        rel = (block - _tcp(hand))*1000.
        gap = np.linalg.norm(rel, axis=1)
        z = (block[:,2]-block[19,2])*1000.
        raised = (z >= 20.) & (gap < 40.)
        end = 135 + 140*c
        window = slice(end-45, end+45)
        intervals = [[end-44+a, end-45+b] for a,b in _runs(raised[window])]
        piece.update(bridge=bool(raised[end-15:end+15].all()),
                     end_pickup_mm=float(z[end-1]), longest=length(raised[window]),
                     intervals=intervals)
        piece.update(_diagnose(rel[window], z[window], gap[window], hand[window,6], end-44))
        held = raised & (hand[:,6] < 3.2)
        held[:20] = False
        piece.update(_event(rel, held, held & (gap < 25.),
                            np.linalg.norm(block[:,:2]-goal, axis=1)*1000.))
    pieces = result["pieces"]
    overlap = _overlap(pieces["red"], pieces["green"])
    result.update(same_hand_overlap=bool(overlap), overlap_steps=overlap)
    result["bridge"] = result["strict"] and all(p["bridge"] for p in pieces.values())
    result["event"] = result["passed"] and not overlap and all(p["event"] for p in pieces.values())
    return result
