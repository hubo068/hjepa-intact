"""Matched red/green demonstrations for the V0.5.2 follow-up.

Run from the A10 project root: python -B src/cache53.py --tag v052p --out cache/v052p
Only train and validation geometry jobs are opened. Physics is offline QC only.
"""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from score51 import COLORS, pick_score

SPLITS = ("train", "val")
TARGETS = (0, 2)
N_PACKETS, START = 28, 4
COUNTS = {"state": (14,), "home": (14,), "target": (3,), "y": (5,14),
          "z": (384,), "anchor": (14,), "prev": (5,14), "x": (149,)}
POS_MM, ANGLE_DEG = .01, .01


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def inventory(plan):
    """Reject leaks or incomplete pairs before resolving any rollout paths."""
    jobs, names, by_seed, seen = [], set(), {}, set()
    for j in plan["jobs"]:
        if j["split"] not in SPLITS or j["mode"] != "geometry":
            continue
        name, seeds, color = j["name"], j["seeds"], j["color"]
        if (not name.replace("_","").isalnum() or name in names
                or len(seeds) != 10 or color not in TARGETS
                or j["arm"] != 1 or j["packets"] != N_PACKETS or j.get("swap")):
            raise ValueError(("invalid geometry job", name))
        names.add(name)
        jobs.append(j)
        for seed in seeds:
            if (seed,color) in seen or by_seed.setdefault(seed, j["split"]) != j["split"]:
                raise ValueError(("duplicated demonstration or cross-partition seed", seed))
            seen.add((seed,color))
    if len(seen) != 2*len(by_seed) or set(by_seed.values()) != set(SPLITS):
        raise ValueError("expected red/green pairs for train and val")
    if "split" in plan:
        for part in SPLITS:
            ids = plan["split"][part]
            if len(ids)!=len(set(ids)) or set(ids) != {s for s,p in by_seed.items() if p == part}:
                raise ValueError("mismatched partition")
        if set(by_seed).intersection(plan["split"].get("test",())):
            raise ValueError("collision with held-out seeds")
    return jobs, by_seed


def finite(x, shape):
    y = np.asarray(x, dtype=np.float64)
    if y.shape != shape or not np.isfinite(y).all():
        raise ValueError(("expected finite values", shape, y.shape))
    return y


def unit(q):
    norms = np.linalg.norm(q,axis=-1, keepdims=True)
    if not np.all(norms > 1e-12):
        raise ValueError("zero orientation")
    return q/norms


def matched(p, q):
    """[three world centres, three XYZW quaternions] after the 20th step."""
    p, q = finite(p,(3,7)), finite(q,(3,7))
    dist = np.linalg.norm(p[:,:3]-q[:,:3], axis=1)
    cos = (unit(p[:,3:])*unit(q[:,3:])).sum(axis=1)
    angle = np.rad2deg(2*np.arccos(np.clip(np.abs(cos),0.,1.)))
    mm, deg = float(1000*dist.max()), float(angle.max())
    return dict(mm=mm, deg=deg, matched=mm <= POS_MM and deg <= ANGLE_DEG)


def initial_pose(row, centers):
    obj = finite([row["objects"][c+"_brick"][:7] for c in COLORS], (3,7))
    x,y,z,w = unit(obj[:,3:]).T
    axis = np.column_stack([2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)])
    np.testing.assert_allclose(obj[:,:3]+.020*axis, centers, atol=1e-5, rtol=0)
    return np.column_stack([centers, obj[:,3:]])


def score_slot(rows, centers, measured, seed, color, name, i):
    if (len(rows) != N_PACKETS or any((r["q"],r["i"],r["arm"],r["color"]) !=
            (q,i,1,color) for q,r in enumerate(rows))):
        raise ValueError(("incomplete sequence or wrong task",name,i))
    obs = finite([r["obs"] for r in rows], (N_PACKETS,14))
    sent = finite([r["sent"] for r in rows], (N_PACKETS,5,14))
    finite([r["det"] for r in rows], (N_PACKETS,3,2,3))
    score = pick_score(centers,obs,sent,1,color,centers=True,measured_steps=measured)
    pose = initial_pose(rows[START], centers[5*START-1])
    held = bool(score["per_color"][COLORS[color]]["held_at_last"])
    return dict(seed=seed, color=color, run=name, slot=i, pose=pose.tolist(),
                accepted_hold=bool(score["success"] and held), held_at_last=held,
                score=score, images_read=0)


def collect(jobs, metadata):
    """Read only the jobs explicitly admitted by inventory()."""
    samples = defaultdict(dict)
    for j in jobs:
        name, seeds, c = j["name"], j["seeds"], j["color"]
        root = Path("runs")/name
        files = ("config.json","trace.jsonl","results.json","centers.npy","measured.npy")
        inputs = metadata["inputs"][name] = dict(split=j["split"], seeds=seeds, color=c,
            files={f:digest(root/f) for f in files})
        status = Path("logs")/(name+".exit")
        if status.exists():
            inputs["exit_sha256"] = digest(status)
            if status.read_text().strip() != "0":
                raise ValueError(("failed run",name))
        cfg, results = read(root/"config.json"), read(root/"results.json")
        for k in ("name","seeds","color","arm","packets","mode","split"):
            if cfg[k] != j[k]:
                raise ValueError(("config/plan mismatch", name,k))
        if cfg.get("swap") or len(results) != len(seeds):
            raise ValueError(("bad batch",name))
        centers = finite(np.load(root/"centers.npy",allow_pickle=False), (140,len(seeds),3,3))
        measured = finite(np.load(root/"measured.npy",allow_pickle=False), (140,len(seeds),14))
        seqs = [[] for _ in seeds]
        with (root/"trace.jsonl").open() as f:
            for row in map(json.loads,f):
                seqs[row["i"]].append(row)
        for i,(seed,r,seq) in enumerate(zip(seeds,results,seqs)):
            if (r["i"] != i or r["seed"] != seed or r["arm"] != 1 or r["target"] != c
                    or r["steps"] != 140 or not r["probe"]):
                raise ValueError(("invalid first episode",name,i))
            item = score_slot(seq,centers[:,i],measured[:,i],seed,c,name,i)
            item["split"] = j["split"]
            metadata["episodes"].append(item)
            samples[seed][c] = (item, seq)
    return samples


def quality(pair):
    x, y = (pair[c][0] for c in TARGETS)
    align = matched(x["pose"], y["pose"])
    rejects = []
    if not align["matched"]:
        rejects.append("settled_mismatch")
    for item in (x,y):
        if not item["accepted_hold"]:
            rejects.append(COLORS[item["color"]]+"_failed_hold")
    return dict(seed=x["seed"], split=x["split"], **align, reasons=rejects,
                accepted=False, windows=0)


def extract(item, seq, stream, images, pixels):
    """Build 24 packets via the deployed interface, with no physics inputs."""
    home = np.asarray(seq[0]["obs"],dtype=np.float64)
    color = item["color"]
    out = []
    for q,r in enumerate(seq):
        state = np.asarray(r["obs"],dtype=np.float64)
        ims = images(q)
        d = stream.read(q, state, ims, np.asarray(r["det"]), r["stage"], color)
        if q < START:
            continue
        if d.get("target") is None:
            if q == START:
                item["target"] = None
                return []
            raise ValueError("lost fixed target")
        target = finite(d["target"], (3,))
        if q == START:
            first = target.copy()
            item["target"] = first.tolist()
        np.testing.assert_allclose(target,first,rtol=0,atol=1e-7)
        row = {k:np.array(d[k],dtype=np.float32,copy=True) for k in ("zstate","anchor","prev","x")}
        row.update(seed=item["seed"],color=color,q=q,state=state,home=home,target=first,
                   y=np.asarray(r["sent"]),rgb=pixels(ims))
        out.append(row)
    if len(out) != N_PACKETS-START:
        raise ValueError("expected 24 uninterrupted demonstration packets")
    return out


def prepare(pair, info, norm):
    import cv2, av
    from features53 import Stream53
    from observe import prepare_frame

    def pixels(ims):
        return np.stack([prepare_frame(av.VideoFrame.from_ndarray(im, format="rgb24")) for im in ims])
    packet = []
    for c in TARGETS:
        item, seq = pair[c]
        root = Path("runs")/item["run"]
        stamp = sha256()
        def images(q):
            ims = []
            for k in range(3):
                p = root/f'{item["slot"]}_{q:03}_{k}.jpg'
                jpg = p.read_bytes()
                stamp.update(p.name.encode())
                stamp.update(sha256(jpg).digest())
                item["images_read"] += 1
                im = cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
                if im is None:
                    raise ValueError(("undecodable camera image",p))
                ims.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
            return ims
        rows = extract(item,seq,Stream53(norm),images,pixels)
        item["image_digest"] = stamp.hexdigest()
        if not rows:
            info["reasons"].append(COLORS[c]+"_not_visible")
        packet.extend(rows)
    if info["reasons"]:
        return []
    info.update(accepted=True,windows=len(packet))
    return packet


def selected(pool, data, by_seed, meta, workers, norm):
    pending = deque()
    for seed in sorted(by_seed):
        group = data[seed]
        info = quality(group)
        meta["checks"].append(info)
        if not info["reasons"]:
            pending.append(pool.submit(prepare,group,info,norm))
        if len(pending)>=workers+1:
            yield from pending.popleft().result()
    for f in pending:
        yield from f.result()


def pack(records, allowed):
    """Ensure no broken colour pairs, duplicate packets or unauthorized seeds."""
    keys = ("seed","color","q")
    arrays = {k:np.asarray([r[k] for r in records],np.int64) for k in keys}
    for k,dims in COUNTS.items():
        v = np.asarray([r[k] for r in records],np.float32)
        if v.shape != (len(records),)+dims or not np.isfinite(v).all():
            raise ValueError(("bad packet array",k,v.shape))
        arrays[k] = v
    expected = [(s,c,q) for s in sorted(allowed) for c in TARGETS for q in range(START,N_PACKETS)]
    if expected != list(zip(*(arrays[k] for k in keys))):
        raise ValueError("nonmatching or missing red/green demonstrations")
    return arrays


def generate(output, plan_path, workers, batch_size):
    import cv2, torch
    from audit import OUT, ROOT
    from features import backbone, encode, SHA
    from fit04 import BASE
    from policy import Agent, restore
    from train import seed, amp

    seed()
    cv2.setNumThreads(1)
    jobs, by_seed = inventory(read(plan_path))
    norm = read(OUT/"norm.json")
    norm_sha, enc_sha = digest(OUT/"norm.json"), digest(BASE/"intact"/"best.pt")
    audit = read(ROOT/"runs/v051_check/check.json")
    if not (audit["passed"] and audit["norm_sha256"] == norm_sha and
            audit["base_sha256"] == enc_sha and norm == read(BASE/"input.json")["norm"]):
        raise ValueError("base encoder or normalization changed")
    start = time.monotonic()
    meta = dict(plan=str(plan_path),plan_sha256=digest(plan_path), split=by_seed,
                observation="q/6, prior history from q0, fixed target at q4, frozen DINO/Fusion",
                y="actual sent [5,14] world commands at 30 Hz, no resampling",
                qc="both exact targets held at final observed boundary after a successful exclusive pickup",
                settled=dict(q=4, center_mm=POS_MM, quaternion_deg=ANGLE_DEG),
                access="Only train/val geometry runs. Held-out seeds checked in plan only. No held-out traces read.",
                normalization=str(OUT/"norm.json"), norm_sha256=norm_sha, weights_sha256=enc_sha,
                dino_sha256=SHA, base=str(BASE/"intact"/"best.pt"),
                code={k:digest(Path(__file__).with_name(k+".py")) for k in
                      ("cache53","features53","condition51","bridge51","score51","phase04","scene04","features","observe","policy")},
                files={},inputs={},checks=[],episodes=[],summary={})
    data = collect(jobs, meta)
    print("QC53",len(data),"layouts",sum(r["accepted_hold"] for r in meta["episodes"]),"held",flush=True)
    net = backbone()
    enc = restore(Agent,BASE/"intact").encoder.requires_grad_(False)
    records = {k:[] for k in SPLITS}
    batch = []
    def flush():
        if not batch:
            return
        rgb = np.concatenate([r.pop("rgb") for r in batch])
        state = torch.as_tensor(np.stack([r.pop("zstate") for r in batch]),device="cuda")
        with torch.inference_mode(),amp():
            z = enc(encode(net,rgb).reshape(len(batch),3,384),state).float().cpu().numpy()
        for row,v in zip(batch,z):
            row["z"] = v
            records[by_seed[row["seed"]]].append(row)
        batch.clear()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,r in enumerate(selected(pool,data,by_seed,meta,workers,norm),1):
            batch.append(r)
            if len(batch)>=batch_size:
                flush()
            if i%480==0:
                print("CACHE53",i,round(time.monotonic()-start,2),flush=True)
    flush()
    for part, rows in records.items():
        checks = [r for r in meta["checks"] if r["split"] == part]
        accepted = [r["seed"] for r in checks if r["accepted"]]
        meta["summary"][part] = dict(roots=len(checks), retained=len(accepted),
            windows=len(rows), seeds=accepted,reasons=Counter(t for r in checks for t in r["reasons"]))
        if rows:
            arrays = pack(rows, accepted)
            f = output/(part+".npz")
            np.savez(f,**arrays)
            meta["files"][f.name] = digest(f)
    meta["seconds"] = time.monotonic()-start
    (output/"metadata.json").write_text(json.dumps(meta,indent=1,allow_nan=False))
    if len(meta["files"])!=2:
        raise ValueError("one or more partitions have no usable pairs, see metadata.json")
    print("CACHE53_DONE",meta["summary"],round(meta["seconds"],2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="v052p")
    parser.add_argument("--out",type=Path,default=Path("cache/v052p"))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--batch",type=int,default=64)
    opt = parser.parse_args()
    if not opt.tag.replace("_","").isalnum() or min(opt.workers,opt.batch)<1:
        parser.error("invalid tag or worker count")
    if opt.out.resolve().parent != Path("cache").resolve():
        parser.error("expected a new cache subdirectory")
    opt.out.mkdir(exist_ok=False)
    generate(opt.out, Path("logs")/(opt.tag+"_plan.json"), opt.workers, opt.batch)
