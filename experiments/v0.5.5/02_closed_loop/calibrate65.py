"""Training-only V0.5.5 wrist, gripper and time convention checks (NumPy).

From the A10 project: python -B src/calibrate65.py 00 --output runs/alignment00.json
Append additional completed train indices (01 .. 06) before --output.
Optional --cache writes packet-aligned examples for both domains. Sensor values
are zero-order held from the past. Only targets use interpolation on future
controls. No cross-robot extrinsic or aperture calibration is inferred here.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import triplet62 as T
import windows62 as W
from triplet62 import require


JAWS = [6, 13]
DOMAIN_HZ = {"sim": 30, "real": 20}


def _grip(x, domain):
    x = np.asarray(x, float)
    require(domain in DOMAIN_HZ and np.isfinite(x).all(), "invalid gripper value or domain")
    return x


def closure(jaw, domain="sim"):
    """Unclipped. 0 = nominal open, 1 = teaching setpoint, not grasp evidence."""
    x = _grip(jaw, domain)
    return (4.5-x)/2.6 if domain=="sim" else (2.8-x)/1.28


def jaw_value(c, domain="sim"):
    v = _grip(c, domain)
    return 4.5-2.6*v if domain=="sim" else 2.8-1.28*v


def encode(origin, pose, domain="sim"):
    """[L,R] x (xyz in recorded axes, local Log(R0.T R), absolute closure)."""
    y = W.encode(origin, pose)
    y[..., JAWS] = closure(y[..., JAWS], domain)
    return y


def _near(rpy, ref):
    """Choose the equivalent extrinsic xyz Euler branch nearest to ref."""
    def nearest(x):
        return x + (2*np.pi)*np.rint((ref-x)/(2*np.pi))
    a = nearest(rpy)
    b = nearest(np.pi + rpy*[1., -1., 1.])
    return np.where(np.sum((a-ref)**2, -1, keepdims=True)
                    <= np.sum((b-ref)**2, -1, keepdims=True), a, b)


def decode(origin, rel, domain="sim"):
    """Restore each wrist independently. No bound projection in this codec."""
    y = W.decode(origin, rel)
    y[..., JAWS] = jaw_value(y[..., JAWS], domain)
    ref, actual = W._pair(origin, y)
    actual[..., 3:6] = _near(actual[..., 3:6], ref[..., 3:6])
    return actual.reshape(y.shape)


def transfer(pose, source_start, dest_start, source="real", dest="sim"):
    """Retarget source displacement, local rotation and closure at a new anchor.

    XYZ displacements keep their recorded axis order and units. This makes a
    representation check possible without claiming a registered world frame.
    """
    require(source != dest, "use different source and destination domains")
    return decode(dest_start, encode(source_start, pose, source), dest)


def history_indices(times, now, hz=30, count=5):
    """Indices and valid mask, oldest first. Empty past uses masked index zero.

    Times must come from one episode. now can be scalar or an array of event
    times. Repeated source indices at higher controller rates are intentional.
    """
    ts = np.asarray(times, float)
    t = np.asarray(now, float)
    require(ts.ndim == 1 and ts.size and np.isfinite(ts).all()
            and np.all(np.diff(ts) > 0) and np.isfinite(t).all(), "episode clock")
    require(np.isscalar(hz) and np.isfinite(hz) and hz > 0
            and type(count) is int and count > 0, "history grid")
    back = np.arange(count-1, -1, -1)
    tick = np.rint(t*hz)
    # Subtract before division for exact on-grid starts. No positive epsilon:
    # if now is just short of a clock edge the next observation stays hidden.
    grid = np.where((tick/hz == t)[...,None], (tick[...,None]-back)/hz,
                    t[...,None]-back/hz)
    idx = ts.searchsorted(grid, side="right") - 1
    return np.maximum(idx, 0), idx >= 0


def resample_plan(origin, plan, src_hz=20, dst_hz=30, steps=5):
    """Interpolate an already predicted command sequence, or supervised targets.

    Return steps commands at k/dst_hz, starting k=1. No extrapolation or
    interpolated future measurements. Euler order is extrinsic xyz, radians.
    Position and jaw interpolate linearly. Rotation follows the shortest arc.
    """
    x = np.asarray(plan, float)
    require(x.ndim >= 2 and x.shape[-1] == 14 and x.shape[-2] > 0
            and np.isfinite(x).all(), "command sequence")
    start = np.broadcast_to(np.asarray(origin, float), x.shape[:-2]+(14,))
    require(type(steps) is int and steps > 0 and np.isfinite(start).all()
            and np.isfinite([src_hz, dst_hz]).all() and min(src_hz, dst_hz) > 0
            and steps*src_hz <= x.shape[-2]*dst_hz, "unsupported time interval")
    if src_hz == dst_hz:
        return x[..., :steps, :].copy()
    u = np.arange(1, steps+1, dtype=float)*src_hz/dst_hz
    j = np.ceil(u).astype(int)
    a = np.concatenate([start[..., None, :], x], axis=-2)[..., j-1, :]
    b = x[..., j-1, :]
    fraction = (u-j+1)[:, None]
    rel = W.encode(a, b)*fraction
    rel[..., JAWS] += (1-fraction)*a[..., JAWS]
    y = W.decode(a, rel)
    # Choose a local Euler branch, then unwrap across adjacent source steps.
    ref, actual = W._pair(a, y)
    angles = _near(actual[..., 3:6], ref[..., 3:6])
    first = start.reshape(*start.shape[:-1], 1, 2, 7)[..., 3:6]
    series = np.concatenate([first, angles], axis=-3)
    actual[..., 3:6] = np.unwrap(series, axis=-3)[..., 1:, :, :]
    return actual.reshape(y.shape)


def packets(states, commands, domain):
    """One complete track on a 30 Hz control grid, aligned before each packet.

    states includes the first pre-action wrist measurement. commands[t] is
    aligned with states[t+1]. For the real record this is a next-pose proxy.
    Returns native 14-vectors as history and R2+closure as training labels.
    Integer grid arithmetic avoids losing every third timestamp to roundoff.
    """
    s, c = np.asarray(states, float), np.asarray(commands, float)
    require(domain in DOMAIN_HZ and c.ndim == 2 and c.shape[1] == 14
            and s.shape == (len(c)+1, 14) and len(c) >= 5
            and np.isfinite(s).all() and np.isfinite(c).all(), "one complete track")
    hz = DOMAIN_HZ[domain]
    steps = (len(c)*30//hz)//5*5
    ticks = np.arange(steps).reshape(-1, 5)
    issued = resample_plan(s[0], c, hz, 30, steps)
    history_ticks = ticks-4
    valid = history_ticks >= 0
    idx = np.maximum(history_ticks*hz//30, 0)
    hist = np.where(valid[..., None], s[idx], 0.)
    src_times = np.where(valid, idx/hz, -1.)
    origin = hist[:, -1]
    # No action from the current packet can become a historical observation.
    labels = encode(origin, issued[ticks], domain)
    return dict(history=hist, history_valid=valid, history_seconds=src_times,
                history_index=np.where(valid, idx, -1), observation_seconds=ticks[:, 0]/30,
                action_seconds=(ticks+1)/30, label=labels)


def _real():
    pilot = T.split()[T.TASKS[0]]["dev"]
    training = T.read(T.OLD)["partitions"]["train"]
    require(len(pilot) == len(set(pilot)) == 48 and set(pilot) <= set(training), "train only")
    for ep in pilot:
        rec = T.load(T.TASKS[0], ep, visual=False)
        s, c = rec["state"][:, :14], rec["action"][:-1, :14]
        require(np.array_equal(c, s[1:]), "recorded next-pose convention changed")
        yield f"real_{ep:06}", s, c


def _crossings(g):
    """First high reading after a low one in <=1 s. A candidate, not a label."""
    lows = np.flatnonzero(g <= .4)
    highs = np.flatnonzero(g >= 1.8)
    first = np.searchsorted(highs, lows)
    possible = first < len(highs)
    a, b = lows[possible], highs[first[possible]]
    ok = (b-a <= 20)
    return list(zip(a[ok], b[ok]))


def real_anchors():
    """Descriptive training-only plateau and preceding peak. Candidate samples,
    not independent grasps. Wrist images verify the sign of the readings.
    """
    report={}
    for hand,col in zip(("left","right"),JAWS):
        samples=[]
        for name,state,_ in _real():
            g=state[:,col]
            for i in range(20,len(g)-20):
                if g[i]>.5 and np.abs(g[i-6:i+6]-g[i]).max()<.06:
                    peak=g[i-20:i].max()
                    if peak>g[i]+.45 and g[i:i+21].max()>g[i]+.45:
                        samples.append([g[i],peak])
        report[hand]=dict(n=len(samples),median=np.median(samples,axis=0).tolist())
    means=np.mean([r["median"] for r in report.values()],axis=0)
    require(np.allclose(means,[1.52,2.8],atol=.005), "real anchors drift")
    return report


def examples(out):
    """Decode four unannotated training frames for visual direction checks."""
    import av
    import cv2
    out.mkdir(parents=True, exist_ok=False)
    picks = {}
    for name, state, _ in _real():
        ep = int(name.split("_")[1])
        for i, hand in enumerate(("left", "right")):
            if hand in picks:
                continue
            g = state[:, JAWS[i]]
            pairs = _crossings(g)
            if not pairs:
                continue
            lo, hi = pairs[0]
            video = T.files(T.TASKS[0], ep)[2+i]
            frames = dict()
            with av.open(str(video)) as stream:
                for j, frame in enumerate(stream.decode(video=0)):
                    if j in (lo, hi):
                        key = "low" if j == lo else "high"
                        t = float(frame.pts * frame.time_base)
                        require(abs(t-j/20) < 1.e-5, "wrist video PTS drift")
                        f = out/(hand+"_"+key+".jpg")
                        require(cv2.imwrite(str(f), frame.to_ndarray(format="bgr24"),
                                           [cv2.IMWRITE_JPEG_QUALITY, 95]), "frame write")
                        frames[key] = dict(frame=j, t=t, raw=float(g[j]), sha=T.sha(f))
                    if j >= hi:
                        break
            require(len(frames) == 2, "wrist sample missing")
            picks[hand] = dict(ep=ep, view=T.VIEWS[i+1], **frames)
        if len(picks) == 2:
            break
    return picks


def _sim(batches):
    design = T.read(Path("logs/v055c_design.json"))
    seen = set()
    for part in batches:
        require(part in [f"{i:02d}" for i in range(7)], "only training batches 00 through 06")
        tag = "train"+part
        path = Path("runs")/("v055c_"+tag+"_sort")
        require((Path("logs")/(path.name+".exit")).read_text().strip() == "0", "incomplete run")
        cfg = T.read(path/"config.json")
        seeds = cfg["job"]["seeds"]
        require(seeds == design["seeds"][tag] and len(set(seeds)) == len(seeds) == 10
                and not seen.intersection(seeds) and abs(cfg["dt"]-1/30) < 1.e-7, "split or clock")
        seen.update(seeds)
        with np.load(path/"state.npz") as z, np.load(path/"tx62.npz") as tx:
            s, c = z["arm"], z["commands"]
            require(s.shape == c.shape == (590, 10, 14) and not z["done"].any()
                    and np.array_equal(c, tx["command_sent"]), "action record mismatch")
        # The first 20 states and commands were inherited from the captured
        # prefix. Recover its actual initial wrist measurements, not home jaws.
        anchor = T.read(path.parent/cfg["job"]["anchor"]/"config.json")
        require(anchor["job"]["seeds"] == seeds, "anchor drift")
        start = np.asarray(anchor["start"])
        require(start.shape == (10, 14), "initial measurement")
        for i, seed in enumerate(seeds):
            yield f"sim_{seed}", np.vstack([start[i], s[:, i]]), c[:, i]


def _max_error(a, b):
    d = W.encode(a, b).reshape(-1, 7)
    return np.array([1000*np.linalg.norm(d[:, :3], axis=1).max(),
                     np.rad2deg(np.linalg.norm(d[:, 3:6], axis=1).max()),
                     np.max(abs(a[..., JAWS]-b[..., JAWS]))])


def summarize(tracks, domain, cache):
    """All native steps, including the simulation settling prefix, are retained."""
    hz = DOMAIN_HZ[domain]
    count = n_steps = n_packets = held = masked = 0
    worst = np.zeros(3)
    ages, jaws, xyz = [], [], []
    for name, state, cmd in tracks:
        pack = packets(state, cmd, domain)
        valid = pack["history_valid"]
        t = pack["history_seconds"]
        lag = pack["observation_seconds"][:, None] - np.arange(4, -1, -1)/30 - t
        require(lag[valid].min() > -1.e-10 and lag[valid].max() < 1/hz, "future or stale sample")
        ages.extend(lag[valid])
        held += int(((np.diff(t, axis=1) == 0) & valid[:, :-1]).sum())
        masked += int((~valid).sum())
        # Round-trip every native control, then audit coincident resampled times.
        actual = decode(state[:-1], encode(state[:-1], cmd, domain).astype(np.float32), domain)
        raw = decode(pack["history"][:, -1], pack["label"].astype(np.float32), domain).reshape(-1,14)
        common = 30//np.gcd(hz, 30)
        dest = np.arange(common, len(raw)+1, common)
        src = dest*hz//30
        worst = np.maximum(worst, _max_error(cmd, actual))
        worst = np.maximum(worst, _max_error(cmd[src-1], raw[dest-1]))
        diff = W.encode(cmd, state[1:]).reshape(-1,2,7)
        xyz.append(1000*np.linalg.norm(diff[..., :3], axis=-1))
        jaws.append(np.stack([cmd[:, JAWS],state[1:,JAWS]], axis=-1))
        count += 1
        n_steps += len(cmd)
        n_packets += len(pack["label"])
        if cache is not None:
            with (cache/(name+".npz")).open("xb") as f:
                np.savez_compressed(f, **pack, domain=domain, native_hz=hz)
    require(count > 0 and np.all(worst < [1.e-3, 1.e-3, 1.e-5]), ("codec drift", worst.tolist()))
    g = np.concatenate(jaws)
    z = closure(g, domain)
    hands = {}
    for i, hand in enumerate(("left", "right")):
        lo, hi = z[:,i,0] <= .2, z[:,i,0] >= .8
        def quantiles(v):
            return np.quantile(v, [.05,.5,.95]).tolist() if v.size else None
        hands[hand] = dict(
            raw_action=quantiles(g[:,i,0]), raw_state=quantiles(g[:,i,1]),
            normalized_action=quantiles(z[:,i,0]), normalized_state=quantiles(z[:,i,1]),
            measured_after_open_cmd=quantiles(z[lo,i,1]), measured_after_close_cmd=quantiles(z[hi,i,1]),
            open_steps=int(lo.sum()), close_steps=int(hi.sum()),
            mean_abs_closure_gap=float(np.abs(z[:,i,0]-z[:,i,1]).mean()),
            xyz_gap_mm=quantiles(np.concatenate(xyz)[:,i]))
    return dict(hz=hz, tracks=count, native_steps=n_steps, packets_30hz=n_packets,
                masked_history_slots=masked, repeated_history_slots=held,
                max_history_age_ms=1000*max(ages), max_error_mm_deg_jaw=worst.tolist(),
                hands=hands)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batches", nargs="+", choices=[f"{i:02d}" for i in range(7)])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--examples", type=Path, help="optional separate, private real wrist frame directory")
    args = p.parse_args()
    require(not args.output.exists() and len(set(args.batches)) == len(args.batches), "duplicate output or run")
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=False)
    stats = dict(batches=args.batches, quantiles=[.05,.5,.95],
                 marker="left,right; metres, local rotation log in radians, absolute nominal closure",
                 closure="real (2.8-g)/1.28, sim (4.5-g)/2.6; no clipping or grip certification",
                 real_anchors=real_anchors(),
                 clock="Past observations held; only action labels interpolated. Nominal 30 Hz packets.",
                 real_action="next measured pose proxy, not issued controls",
                 frame="Recorded axes; no wrist or camera registration to an external frame",
                 real=summarize(_real(), "real", args.cache),
                 sim=summarize(_sim(args.batches), "sim", args.cache))
    if args.examples:
        stats["examples"] = examples(args.examples)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
    print(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    main()
