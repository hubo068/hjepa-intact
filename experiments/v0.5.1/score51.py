"""Offline single-pick audit, never policy input.

Steps are one-based. xyz[19] is the settled position *after* step 20,
obs[4] the simultaneous measured state before packet 5. A 15-step hold
requires all 15 physical heights and proximity to the measured finger pad.
Between measured endpoints only, the pad position is linearly interpolated.
The last five steps have no next observation and cannot certify a grasp.
"""
import numpy as np

COLORS = ("red", "yellow", "green")
SETTLE, HOLD = 20, 15
HEIGHT, RADIUS = .020, .040


def _tcp(poses):
    # Same offset as worker45.tcp. R_xyz @ e_x is independent of roll.
    pitch, yaw = poses[:, 4], poses[:, 5]
    axis = np.column_stack((np.cos(yaw)*np.cos(pitch),
                            np.sin(yaw)*np.cos(pitch), -np.sin(pitch)))
    return poses[:, :3] + .154*axis


def _streak(flag):
    end = None
    run = longest = 0
    for j, ok in enumerate(flag):
        run = run+1 if ok else 0
        longest = max(run, longest)
        if run == HOLD and end is None:
            end = SETTLE+1+j
    return end, longest


def pick_score(xyz, obs, sent, arm, color, *, centers=False, measured_steps=None):
    """Score the requested colour with the assigned arm, in metres and radians.

    Pass centers=True for true per-step centres including object rotation.
    The default accepts legacy root positions and assumes upright bricks.
    success requires an exclusive target hold; later loss is reported separately.
    Commands are only used for tracking diagnostics, never for grasp evidence.
    """
    xyz, obs, sent = [np.asarray(x, dtype=float) for x in (xyz, obs, sent)]
    nq = len(obs)
    if (nq < 5 or xyz.shape != (nq*5,3,3) or obs.shape != (nq,14)
            or sent.shape != (nq,5,14) or arm not in (0,1) or color not in range(3)
            or not all(np.isfinite(x).all() for x in (xyz, obs, sent))):
        raise ValueError("expected finite aligned xyz, obs, sent for one arm and colour")
    arm, color = int(arm), int(color)
    other = [i for i in range(3) if i != color]
    pts = xyz if centers else xyz + np.array([0., 0., .020])
    measured = obs.reshape(nq, 2, 7)[4:, arm]
    actual_steps = np.arange(SETTLE, nq*5, 5)
    first, last = SETTLE-1, int(actual_steps[-1])
    steps = np.arange(SETTLE+1, last+1)
    tcp = _tcp(measured)
    pad = np.column_stack([np.interp(steps, actual_steps, v) for v in tcp.T])
    if measured_steps is not None:
        raw = np.asarray(measured_steps,float)
        if raw.shape != (nq*5,14) or not np.isfinite(raw).all():
            raise ValueError('invalid per-step data')
        np.testing.assert_allclose(raw[4:-1:5],obs[1:],rtol=0.,atol=1e-5)
        pad = _tcp(raw.reshape(-1,2,7)[steps-1,arm])
    jaw = measured[:, 6]
    issued = sent.reshape(nq*5,2,7)[first:last, arm, 6]
    gap = jaw-issued[::5]
    # All brick heights including the unobserved tail are retained for diagnostics.
    h = pts[:,:,2]-pts[first,:,2]
    dm = np.linalg.norm(pts[actual_steps-1]-tcp[:,None,:], axis=2)
    d = np.linalg.norm(pts[steps-1]-pad[:,None,:], axis=2)
    lifted = h[steps-1] >= HEIGHT-1e-8
    near = d <= RADIUS+1e-8
    evidence = lifted & near
    per = {}
    for c, label in enumerate(COLORS):
        hit, duration = _streak(evidence[:, c])
        _, elevated = _streak(lifted[:,c])
        _, all_lift = _streak(h[SETTLE:,c] >= HEIGHT-1e-8)
        found = np.flatnonzero(evidence[4::5,c])+1
        closest = int(dm[:,c].argmin())
        # Loss and suspected slip are diagnostics. A drop whilst opening is
        # different from a drop with a non-opening jaw. Use measured data only.
        lost_at, slip_at, open_at = None, None, None
        for j in found:
            z = h[actual_steps[j]-1,c]
            for k in range(j+1, min(j+5, len(actual_steps))):
                later = int(actual_steps[k])
                if dm[k,c] <= RADIUS+1e-8 or z-h[later-1,c] < .010-1e-8:
                    continue
                if lost_at is None:
                    lost_at = later
                if jaw[j:k+1].max()-jaw[j] >= .2 or jaw[k] >= 4.:
                    open_at = open_at or later
                else:
                    slip_at = slip_at or later
                break
        lift = float(h[SETTLE:,c].max())
        per[label] = dict(stable=hit is not None, stable_step=hit, held_steps=duration,
                          min_mm=float(1000*dm[closest,c]),
                          nearest_step=int(actual_steps[closest]), jaw_at_nearest=float(jaw[closest]),
                          lift_mm=1000*lift, lifted=lift>=HEIGHT-1e-8,
                          lift_only=bool(lift>=HEIGHT-1e-8 and hit is None),
                          elevated_steps=elevated, elevated_steps_with_tail=all_lift,
                          boundary_hits=len(found), held_at_last=bool(len(found) and found[-1]==len(jaw)-1),
                          loss_step=lost_at, slip=slip_at is not None, slip_step=slip_at,
                          open_loss_step=open_at,
                          peak_abs_gap_mrad=float(1000*np.abs(gap[found]).max()) if len(found) else None)
    target = per[COLORS[color]]
    others = [per[COLORS[c]] for c in other]
    wrong = any(row["stable"] for row in others)
    multi_step, multi_duration = _streak(evidence.sum(1) >= 2)
    multi = multi_step is not None
    return dict(success=bool(target["stable"] and not wrong and not multi),
                wrong=wrong, multi=multi, multi_step=multi_step, multi_steps=multi_duration,
                arm=arm, color=color, target=COLORS[color], target_held=target["stable"],
                slip=target["slip"], lift_only=target["lift_only"], stable_step=target["stable_step"],
                held_steps=target["held_steps"], held_at_last=target["held_at_last"],
                min_mm=target["min_mm"], lift_mm=target["lift_mm"],
                other_min_mm=min(row["min_mm"] for row in others),
                other_lift_mm=max(row["lift_mm"] for row in others),
                jaw_min=float(jaw.min()), jaw_max=float(jaw.max()), jaw_last=float(jaw[-1]),
                cmd_jaw_min=float(sent[4:,:,arm*7+6].min()),
                cmd_jaw_max=float(sent[4:,:,arm*7+6].max()),
                final_seen_step=last, ignored_tail_steps=nq*5-last,
                positions="center" if centers else "upright_root_estimate",
                tcp_source="per_step" if measured_steps is not None else "interpolated",per_color=per)
