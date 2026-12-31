"""Causal fallback for a dispatch with no valid visual target.

Preserve all original detections. Only consult earlier front RGB detections
when an assignment would otherwise be skipped. No command or object truth
enters this module's policy path. The world-coordinate check in stress() is
performed after prediction and is never used to select or reject a target.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

START = (4, 32, 60)
COLORS = ("red", "yellow", "green")
# A 6 Hz history. Six earlier samples beyond the four native dispatch samples.
TICKS = tuple(sorted({q for t in START for q in range(max(1, t-9), t+1)}))
RECORD = "vision100.json"


def _require(test, message):
    if not test:
        raise ValueError(message)


def _work(x):
    return .005 < x[0] < .18 and -.61 < x[1] < .08


def consensus(samples, q, paper=False):
    """Recent 3-view median with a contradiction veto, positions in metres."""
    _require(all(t <= q for t in samples), "future observation")
    valid = sorted(t for t, (_, s) in samples.items() if s >= (.65 if paper else .45))
    # Never bridge a gap longer than 1 s. Check low confidence detections
    # too, since a weak newer observation may already show object motion.
    if len(valid) < 3 or q-valid[-1] > 6 or valid[-3] < q-9:
        return None, [], "insufficient"
    selected = valid[-3:]
    points = np.stack([samples[t][0] for t in selected])
    xy = np.median(points, axis=0)
    if np.linalg.norm(points-xy, axis=1).max() > .010:
        return None, selected, "unstable"
    if any(t >= selected[0] and score >= .20 and np.linalg.norm(p-xy) > .015
           for t, (p, score) in samples.items()):
        return None, selected, "conflict"
    if not paper and not _work(xy):
        return None, selected, "workspace"
    return xy, selected, "consensus"


class Vision:
    """Drop-in closed65.Vision using the original, unmodified primary detector."""

    def __init__(self, enable=True):
        import sensor65
        _require(tuple(sensor65.START) == START, "dispatch clock changed")
        self.primary = sensor65.Vision()
        self.enable = enable
        self.frames = {}
        self.decisions = []
        self.targets = [False]*3
        self.extra = {}

    def _recover(self, q, c):
        from sensor65 import backproject
        block, paper = {}, {}
        for t, frame in self.frames.items():
            if t < q-9:
                continue
            for k, samples, z in ((0, block, -.220), (1, paper, -.233)):
                uv = frame[c, k]
                samples[t] = backproject(uv[:2], z)[:2], float(uv[2])
        pick, times, source = consensus(block, q)
        sheet = self.primary.papers[c]
        if sheet is None:
            sheet, seen, status = consensus(paper, q, paper=True)
        else:
            seen, status = [], "primary"
        meta = dict(block=source, frames=times, paper=status, paper_frames=seen)
        if pick is None or sheet is None:
            return None, meta
        return np.r_[pick, sheet[:2]], meta

    def step(self, q, front):
        import sensor65
        _require(q == len(self.primary.history), "nonsequential observations")
        ids, skills, goals = self.primary.step(q, front)
        if q in TICKS:
            frame = self.primary.history[-1]
            if frame is None:
                frame = sensor65.detect(front)
            _require(frame.shape == (3, 2, 3) and np.isfinite(frame).all(), "bad detection")
            self.frames[q] = frame.copy()
        if q in START:
            c = START.index(q)
            self.targets[c] = self.primary.targets[c]
            extra, meta = None, {}
            if not self.targets[c]:
                extra, meta = self._recover(q, c)
                if extra is not None and self.enable:
                    self.extra[c] = extra
                    self.targets[c] = True
            self.decisions.append(dict(q=q, direct=bool(self.primary.targets[c]),
                eligible=extra is not None, used=c in self.extra, **meta))
        if self.extra:
            tokens, unit = sensor65.signal(q)
            for a, token in enumerate(tokens):
                if not token:
                    continue
                c = (token-1)//sensor65.SPAN
                if c in self.extra:
                    _require(ids[a] == 0, "attempt to replace an active assignment")
                    ids[a], skills[a], goals[a] = token, unit[a], self.extra[c]
        return ids, skills, goals

    def record(self):
        _require(tuple(self.frames) == TICKS and len(self.decisions) == 3, "missing detections")
        return dict(frames=[f.tolist() for f in self.frames.values()], decisions=self.decisions)


@contextmanager
def installed(folder=None, enable=True):
    """Wrap one deploy68.execute call, restoring the previous observer on exit."""
    import closed65
    tracks = []

    def build():
        v = Vision(enable)
        tracks.append(v)
        return v

    with patch.object(closed65, "Vision", build):
        yield tracks
    if folder is not None:
        _require(len(tracks) == 10, "expected one panel")
        with (Path(folder)/RECORD).open("x", encoding="utf8") as f:
            json.dump(dict(ticks=TICKS, enabled=enable, tracks=[t.record() for t in tracks]),
                      f, allow_nan=False, separators=(",", ":"))


def audit(folder, enable=None):
    """Replay detector outputs, checking all deployed labels, goals and masks."""
    import sensor65
    d = Path(folder)
    raw = (d/RECORD).read_bytes()
    data = json.loads(raw)
    enabled = data["enabled"]
    _require(type(enabled) is bool and (enable is None or enable == enabled), "wrong mode")
    _require(data["ticks"] == list(TICKS) and len(data["tracks"]) == 10, "bad record")
    counts = {k: [0]*3 for k in ("direct", "eligible", "used")}
    targets = json.loads((d/"targets.json").read_text())
    _require(len(targets) == 10, "missing targets")
    with np.load(d/"deployed.npz", allow_pickle=False) as z:
        expected = [z[k] for k in ("ids", "skills", "goals")]
    with patch.object(sensor65, "detect", lambda f: f):
        for i, item in enumerate(data["tracks"]):
            frames = dict(zip(TICKS, np.asarray(item["frames"], dtype=np.float32), strict=True))
            v = Vision(enabled)
            actual = [v.step(q, frames.get(q)) for q in range(118)]
            for x, y in zip(zip(*actual[4:]), expected):
                np.testing.assert_array_equal(np.stack(x), y[i])
            _require(v.targets == targets[i] and v.record() == item, "changed decision")
            for c, decision in enumerate(v.decisions):
                for k in counts:
                    counts[k][c] += int(decision[k])
    return dict(sha=hashlib.sha256(raw).hexdigest(), enabled=enabled, **counts)


# Only archived training and development observations are eligible here.
FULL = ("train00", "dev")
SPARSE = ("v056_dev98_C101_3072_0", "v056_dev98_C000_3072_0")
SAMPLES = (10, 20, 30, 40, 50, 60)


def inputs():
    """Static file manifest for CPU replay; never reads held-out screen layouts."""
    files = ["logs/v055c_design.json"]
    for tag in FULL:
        base = "runs/v055c_"+tag
        files += [f"cache/v055c/{tag}.json"]
        files += [base+"_sort/"+f for f in ("config.json", "state.npz", "views65.zip")]
        files += [base+f"_capture/{i}_{q:03}_0.jpg" for i in range(10) for q in range(1, 5)]
    for tag in SPARSE:
        files += [f"runs/{tag}/config.json"]
        files += [f"runs/{tag}/{i}_{q:03}_0.jpg" for i in range(10) for q in SAMPLES]
    return files


def _predict(frames, c):
    """Replay only to the selected dispatch, with no access to the truth file."""
    import sensor65
    t = START[c]
    with patch.object(sensor65, "detect", lambda f: f):
        v = Vision()
        for q in range(t+1):
            ids, _, goals = v.step(q, frames.get(q))
    arm = int(c != 1)
    _require(bool(ids[arm]) == v.targets[c], "dispatch mismatch")
    return dict(**v.decisions[c], pick=goals[arm, :2].tolist() if v.targets[c] else None)


def _summarize(rows):
    out = {}
    for color in COLORS[1:]:
        values = [x for x in rows if x["color"] == color]
        by_case = {}
        for mode in ("clean", "masked"):
            case = [x[mode] for x in values]
            valid = [r for r in case if r["error_mm"] is not None]
            good = [r for r in valid if r["error_mm"] <= 15.]
            by_case[mode] = dict(n=len(case), direct=sum(r["direct"] for r in case),
                direct_good=sum(r["direct"] for r in good), used=sum(r["used"] for r in case),
                good=len(good), over15=len(valid)-len(good), missing=len(case)-len(valid))
        out[color] = by_case
    return out


def stress(root="."):
    """Compare unaltered front observations with a 4-packet blackout.

    At the second and third dispatches only, all four native detector
    observations are replaced by uniform RGB. Each case is independent.
    The rollout is fixed, so this measures detection, not grasp success.
    Sparse prior online snapshots are reported separately by visibility only.
    """
    import cv2
    from zipfile import ZipFile
    from measure57 import xyz
    from sensor65 import detect

    def image(data):
        rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        _require(rgb is not None, "invalid JPEG")
        return detect(rgb[:, :, ::-1])

    def file(path):
        return json.loads(path.read_text(encoding="utf8"))

    root = Path(root)
    cv2.setNumThreads(1)
    seeds = file(root/"logs/v055c_design.json")["seeds"]
    _require(len(set(seeds["train00"]+seeds["dev"])) == 20, "duplicate roots")
    blank = detect(np.full((720, 1280, 3), 114, np.uint8))
    _require(not np.any(blank), "mask retained a target")
    results = {}
    for tag in FULL:
        run = root/"runs"/f"v055c_{tag}_sort"
        src = root/"runs"/f"v055c_{tag}_capture"
        cfg = file(run/"config.json")
        _require(cfg["job"]["seeds"] == seeds[tag] and cfg["job"]["anchor"] == src.name,
                 "wrong demonstration")
        hashes = file(root/f"cache/v055c/{tag}.json")["source"]
        for k in ("views65.zip", "state.npz"):
            with (run/k).open("rb") as stream:
                h = hashlib.sha256()
                for part in iter(lambda: stream.read(1024**2), b""):
                    h.update(part)
            _require(h.hexdigest() == hashes[k], "demonstration SHA mismatch")
        rows = []
        with ZipFile(run/"views65.zip") as z:
            for i, seed in enumerate(seeds[tag]):
                frames = {}
                for q in TICKS:
                    key = f"{i}_{q:03}_0.jpg"
                    frames[q] = image((src/key).read_bytes() if q <= 4 else z.read(key))
                for c in (1, 2):
                    masked = frames.copy()
                    for q in range(START[c]-3, START[c]+1):
                        masked[q] = blank
                    rows.append(dict(seed=seed, color=COLORS[c],
                        clean=_predict(frames, c), masked=_predict(masked, c)))
        # Object poses enter here only, after all policy outputs have been recorded.
        with np.load(run/"state.npz", allow_pickle=False) as archive:
            obj = archive["objects"]
        for row in rows:
            c = COLORS.index(row["color"])
            ind = cfg["objects"].index(row["color"]+"_brick")
            idx = seeds[tag].index(row["seed"])
            center = xyz(obj[5*START[c]-1, idx, ind][None], .020)[0, :2]
            for mode in ("clean", "masked"):
                x = row[mode]
                x["error_mm"] = None if x["pick"] is None else float(np.linalg.norm(center-x["pick"])*1000.)
        results[tag] = dict(summary=_summarize(rows), rows=rows)
    # Previous policy traces only retained every tenth frame. Never treat
    # those sparse frames as the actual dispatch observations.
    sparse = {}
    for tag in SPARSE:
        d = root/"runs"/tag
        _require(file(d/"config.json")["job"]["seeds"] == seeds["dev"], "wrong split")
        counts = {}
        for q in SAMPLES:
            frames = [image((d/f"{i}_{q:03}_0.jpg").read_bytes()) for i in range(10)]
            counts[str(q)] = (np.stack(frames)[:, :, 0, 2] >= .45).sum(0).tolist()
        sparse[tag] = counts
    return dict(full=results, sparse=sparse, threshold_mm=15., masked_packets=4)
