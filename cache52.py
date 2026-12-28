"""Build matched simulation caches for V0.5.2 using historical V0.5 rollouts only.

Use one noactor demonstration per old layout. Keep successful pickup segments,
even in episodes that subsequently time out. Object poses are used only for
offline selection, never by the Stream, actor or encoder. No robot data read.
"""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
import warnings

import numpy as np

COLORS = ("red", "yellow", "green")
RUNS = Path("runs")
REPORT = RUNS / "v050_report"
MANIFESTS = ("v050_paired100.csv", "supplement.csv")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inventory():
    """Use every noactor root, ignoring success and post-settle inclusion."""
    by_run, seen = defaultdict(dict), set()
    for name in MANIFESTS:
        with (REPORT / name).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["method"] != "noactor":
                    continue
                run, i, seed = r["run"], int(r["slot"]), int(r["seed"])
                if (Path(run).name != run or not run.startswith(("v050_paired100_", "v050_settled_"))
                        or not run.endswith("_noactor") or seed in seen or i in by_run[run]):
                    raise ValueError((run, i, seed))
                seen.add(seed)
                by_run[run][i] = seed
    if len(seen) != 140:
        raise ValueError(("expected all historical layouts", len(seen)))
    seeds = np.random.default_rng(52002).permutation(sorted(seen)).tolist()
    split = {s: ("val" if i < 28 else "train") for i, s in enumerate(seeds)}
    return by_run, split


def physical(row, arm):
    """Return distances from the measured finger centre, with XYZW quaternions."""
    obj = np.asarray([row["objects"][k + "_brick"][:7] for k in COLORS])
    # Unit quaternion rotating the local Z axis of the 40 mm cube.
    x, y, z, w = obj[:, 3:].T
    axis = np.column_stack([2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)])
    centres = obj[:, :3] + .020 * axis
    hand = np.asarray(row["obs"]).reshape(2, 7)[arm]
    pitch, yaw = hand[4:6]
    tcp = hand[:3] + .154 * np.array([np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), -np.sin(pitch)])
    return np.linalg.norm(centres-tcp, axis=1), centres[:, 2]


def assess(rows, xyz, j):
    """j is the first close packet. xyz ends BEFORE the auto-reset sample."""
    r = rows[j]
    a, c = r["arm"], r["color"]
    key = lambda x: (x["arm"], x["color"], x["attempt"], x["leg"])
    b = j
    while b > 0 and rows[b-1]["stage"] in ("approach", "descend", "align", "observe") and key(rows[b-1]) == key(r):
        b -= 1
    while b < j and rows[b]["stage"] == "observe":
        b += 1
    k = j
    while k < len(rows) and rows[k]["stage"] in ("close", "squeeze", "lift", "check", "secure", "verify") and key(rows[k]) == key(r):
        k += 1
    dispatch = next((e["job"] for row in rows[:j+1][::-1] for e in row["events"] if e["kind"] == "dispatch"), None)
    correct = dispatch is not None and dispatch["correction"]
    rec = dict(begin=b, close=j, end=k, arm=a, color=c, attempt=r["attempt"], leg=r["leg"],
               correction=bool(correct), retry=int(r["attempt"] > 1 or correct))
    def exclude(reason):
        return dict(rec, accepted=False, reason=reason)
    if not (b >= 4 and b < j and rows[b]["stage"] == "approach" and k+1 < len(rows)
            and any(row["stage"] == "lift" for row in rows[j:k])):
        return exclude("incomplete_sequence")
    if not dispatch or (dispatch["arm"], dispatch["object"], dispatch["leg"]) != (a, COLORS[c], r["leg"]):
        return exclude("dispatch_mismatch")
    if not all(rows[i]["stage"] == "carry" and key(rows[i]) == key(r) for i in (k, k+1)):
        return exclude("not_continuing_correct_carry")
    # Inspect all 15 original control frames ending at q=k+1. Compare the
    # target's height to its own pre-close rest position. Three pose checks
    # provide independent evidence that the block is actually at the hand.
    end = 5*(k+1)
    if end > len(xyz) or end - 15 < 5*j:
        return exclude("truncated")
    z0 = xyz[5*j-1,:,2]
    heights = xyz[5*j:end,:,2] - z0
    rec["min_hold_mm"] = float(heights[-15:,c].min()*1000)
    rec["peak_other_mm"] = float(np.delete(heights,c,axis=1).max()*1000)
    if abs(z0[c]+.240) > .012:
        return exclude("not_initially_flat")
    if rec["min_hold_mm"] < 20:
        return exclude("insufficient_hold")
    if rec["peak_other_mm"] >= 20:
        return exclude("other_lift")
    observed = [physical(rows[i], a) for i in (k-1,k,k+1)]
    rec["max_pad_mm"] = float(1000*max(dist[c] for dist,_ in observed))
    if rec["max_pad_mm"] > 40:
        return exclude("not_near_pad")
    if min(cent[c] for _,cent in observed) < z0[c]+.040:
        return exclude("centre_low")
    return dict(rec, accepted=True)


def resample(sent):
    """8 raw 30 Hz steps => 5 steps at 20 Hz. Only interpolate within one skill."""
    from scipy.spatial.transform import Rotation, Slerp
    sent = np.asarray(sent, dtype=np.float64)
    if sent.shape != (8,14) or not np.isfinite(sent).all():
        raise ValueError("invalid action block")
    # Interpolate continuous XYZ and jaw trajectories, then use SO(3) for RPY.
    t = np.arange(1,6)*1.5
    lo, hi = np.floor(t).astype(int)-1, np.ceil(t).astype(int)-1
    out = sent[lo] + (sent[hi]-sent[lo])*(t-np.floor(t))[:,None]
    for cols in (slice(3,6),slice(10,13)):
        r = Rotation.from_euler("xyz", sent[:,cols])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
            out[:,cols] = Slerp(np.arange(1,9), r)(t).as_euler("xyz")
    return out


def targets(rows, xyz, stage):
    selected, audit = {}, []
    for j,r in enumerate(rows):
        if r["stage"] != "close" or (j and rows[j-1]["stage"] == "close"):
            continue
        check = assess(rows, xyz, j)
        audit.append(check)
        if not check["accepted"]:
            continue
        qs = []
        for i in range(check["begin"], check["end"]-1):
            skill = stage(rows[i]["stage"])
            if skill not in ("approach","grasp","lift") or stage(rows[i+1]["stage"]) != skill:
                continue
            if i in selected:
                raise ValueError("overlapping pick windows")
            selected[i] = check["retry"]
            qs.append(i)
        check["windows"] = qs
    return selected, audit


def load_rows(by_run, split, metadata):
    from bridge51 import stage51
    for run, slots in sorted(by_run.items()):
        root = RUNS / run
        files = ("config.json", "results.json", "trace.jsonl", "brick_xyz.npy")
        metadata["inputs"][run] = {f:digest(root/f) for f in files}
        results, cfg = read(root/"results.json"), read(root/"config.json")
        if Path("logs",run+".exit").read_text().strip() != "0":
            raise ValueError(("failed rollout",run))
        seqs = defaultdict(list)
        with (root/"trace.jsonl").open() as f:
            for x in map(json.loads, f):
                seqs[x["i"]].append(x)
        if set(seqs) != set(slots):
            raise ValueError(run)
        xyz = np.load(root/"brick_xyz.npy", allow_pickle=False)
        for i,seed in sorted(slots.items()):
            r, rows = results[i], seqs[i]
            steps = r["steps"]
            if (r["i"] != i or r["seed"] != seed or cfg["seeds"][i] != seed
                or r["variant"] != "noactor" or cfg["variants"][i] != "noactor"
                or r["case"] != "clean" or any(x["stress"] for x in rows)
                or [x["q"] for x in rows] != list(range((steps+4)//5))):
                raise ValueError((run, i, seed))
            track = xyz[:steps-1,i]  # Last frame is auto-reset.
            pose = np.array([[x["objects"][c+"_brick"][:3] for c in COLORS] for x in rows[1:]])
            np.testing.assert_allclose(track[4::5], pose, rtol=0, atol=1e-5)
            keep, checks = targets(rows, track, stage51)
            rec = dict(seed=seed, run=run, slot=i, split=split[seed], steps=steps,
                       episode_success=r["success"], checks=checks, windows=len(keep))
            metadata["episodes"].append(rec)
            if keep:
                yield root, rows, keep, rec


def prepare(job, norm):
    import cv2, av
    from bridge51 import signal51, stage51, to_real
    from condition51 import Stream
    from observe import prepare_frame
    from phase04 import PhaseTracker, STAGES
    from scene04 import wrist
    root, rows, keep, rec = job
    i = rec["slot"]
    stream, tracker = Stream(norm), PhaseTracker()
    home = rows[0]["obs"]
    states = to_real(np.asarray([r["obs"] for r in rows]), home)
    rgb_hash = sha256()
    out = []
    for q in range(max(keep)+1):
        row = rows[q]
        views = []
        for j in range(3):
            if j==0 and q not in keep:
                continue
            path = root / f"{i}_{q:03}_{j}.jpg"
            jpg = path.read_bytes()
            rgb_hash.update(path.name.encode())
            rgb_hash.update(sha256(jpg).digest())
            image = cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(str(path))
            views.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        wr = np.stack([wrist(view) for view in views[-2:]])
        state = states[q]
        signal = signal51(state, row["det"], wr, tracker)
        skill = stage51(row["stage"])
        kwargs = {} if skill is None else dict(arm=row["arm"], color=row["color"], skill=skill)
        packet = stream.step(state, signal, q/6., **kwargs)
        if q not in keep:
            continue
        raw = np.vstack((row["sent"],rows[q+1]["sent"][:3]))
        target = (to_real(resample(raw),home)-stream.am)/stream.std
        rgb = np.stack([prepare_frame(av.VideoFrame.from_ndarray(x, format="rgb24")) for x in views])
        out.append(dict(**packet, rgb=rgb, y=target, seed=rec["seed"], retry=keep[q],
                        stage=STAGES.index(skill), source=f"{root.name}/{i}", frame=5*q, color=row["color"], arm=row["arm"]))
    rec["image_digest"] = rgb_hash.hexdigest()
    return out


def pool_map(pool, jobs, norm, pending):
    work = deque()
    for job in jobs:
        work.append(pool.submit(prepare,job,norm))
        if len(work) >= pending:
            yield from work.popleft().result()
    for future in work:
        yield from future.result()


def main():
    import cv2, torch
    from audit import OUT
    from features import backbone, encode, SHA
    from fit04 import BASE
    from policy import Agent, restore
    from train import amp, seed as seed_train
    args = argparse.ArgumentParser()
    args.add_argument("--workers", type=int, default=6)
    args.add_argument("--output", default="v052_sim")
    args.add_argument("--batch", type=int, default=64)
    opt = args.parse_args()
    if not opt.output.replace("_","").isalnum() or min(opt.workers, opt.batch) < 1:
        raise ValueError("invalid cache options")
    output = Path("cache")/opt.output
    output.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    seed_train()
    by_run, split = inventory()
    report = read(RUNS/"v050_skill"/"skillfit.json")
    norm = read(BASE / "input.json")["norm"]
    if (norm != read(OUT/"norm.json") or digest(OUT/"norm.json") != report["norm_sha256"]
            or digest(OUT/"split.json") != report["split_sha256"]
            or digest(BASE/"intact"/"best.pt") != report["weights_sha256"]):
        raise ValueError("reference encoder, split or normalization changed")
    metadata = dict(dino_sha256=SHA, norm_sha256=report["norm_sha256"], weights_sha256=report["weights_sha256"],
                    source="V0.5 noactor clean, all 100+40 layouts, one demonstration each",
                    split_seed=52002, split=split, manifests={f:digest(REPORT/f) for f in MANIFESTS},
                    inputs={}, episodes=[], summary={}, files={}, code={k:digest(Path(__file__).with_name(k+".py"))
                      for k in ("cache52","condition51","bridge51","phase04","scene04","features","observe","policy")},
                    filter="correct carry, >=20mm lift for 15 steps, <=40mm pad on 3 checks, no co-lift",
                    timing="30 Hz -> 20 Hz from next eight commands in same skill, RPY SLERP, linear XYZ/jaws")
    t = time.monotonic()
    records = {k:[] for k in ("train","val")}
    net = backbone()
    enc = restore(Agent,BASE/"intact").encoder.requires_grad_(False)
    batch = []
    def flush():
        if not batch:
            return
        rgb = np.concatenate([r.pop("rgb") for r in batch])
        state = torch.as_tensor(np.stack([r.pop("zstate") for r in batch]),device="cuda")
        with torch.inference_mode(),amp():
            z = enc(encode(net,rgb).reshape(len(batch),3,384),state).float().cpu().numpy()
        for row,value in zip(batch,z):
            row["z"] = value
            records[split[row["seed"]]].append(row)
        batch.clear()
    with ThreadPoolExecutor(max_workers=opt.workers) as pool:
        for n,r in enumerate(pool_map(pool,load_rows(by_run,split,metadata),norm,opt.workers+1),1):
            batch.append(r)
            if len(batch) >= opt.batch:
                flush()
            if n%512==0:
                print("CACHE52",n,round(time.monotonic()-t,2),flush=True)
    flush()
    if set(x["seed"] for x in metadata["episodes"]) != set(split):
        raise ValueError("incomplete historical coverage")
    metadata["checks"] = Counter(g.get("reason","accepted") for r in metadata["episodes"] for g in r["checks"])
    for k,rs in records.items():
        if not rs or len(set((r["seed"],r["frame"]) for r in rs)) != len(rs):
            raise ValueError(("empty or duplicate samples",k))
        arrays = {key:np.stack([r[key] for r in rs]) for key in rs[0]}
        if not all(np.isfinite(arrays[key]).all() for key in ("z","y","anchor","prev","x")):
            raise ValueError("nonfinite model inputs")
        out = output/(k+".npz")
        np.savez(out,**arrays)
        metadata["files"][out.name] = digest(out)
        metadata["summary"][k] = dict(windows=len(rs), roots=len(set(arrays["seed"])),
                        retry=int(arrays["retry"].sum()), stages=Counter(arrays["stage"].tolist()),
                        color=Counter(arrays["color"].tolist()), arm=Counter(arrays["arm"].tolist()))
    metadata["seconds"] = time.monotonic()-t
    (output/"metadata.json").write_text(json.dumps(metadata,indent=1,allow_nan=False))
    print("CACHE52_DONE",metadata["summary"],metadata["checks"],metadata["seconds"],flush=True)


if __name__ == "__main__":
    main()
