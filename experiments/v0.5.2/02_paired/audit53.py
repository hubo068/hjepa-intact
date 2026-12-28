"""Post-run paired audit of the V0.5.2 supplement, simulation only.

Run at the A10 project root: python src/audit53.py --tag v052p
Only the simulation jobs marked split=test in the fixed plan enter this report.
No access to demonstration datasets, no feedback to the simulator.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from score51 import COLORS, pick_score, _tcp

PAIRS = (("Full", "Head"), ("Full", "BC"), ("Full", "Abs"), ("Full", "One"),
         ("Full", "Old"), ("Full", "Swap"), ("Guard", "Full"), ("Full", "Random"))
PRIMARY = {"Full-Head","Full-BC","Full-Random","Full-Abs","Full-One"}
DRAWS = 20_000
N_ROOTS = 20


def load(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def median(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def first(mask):
    """One-based first crossing after the 20-step warmup."""
    hits = np.flatnonzero(mask[20:])
    return int(hits[0]+21) if len(hits) else None


def episode(seq, measured, centers, arm, color):
    """Recover execution metrics. Step 80 precedes the fixed close phase."""
    obs = np.asarray([q["obs"] for q in seq], float)
    sent = np.asarray([q["sent"] for q in seq], float)
    require(len(seq) == 28, "unexpected probe length")
    row = pick_score(centers, obs, sent, arm, color, centers=True, measured_steps=measured)
    hand = _tcp(measured.reshape(-1,2,7)[:,arm])
    desired = _tcp(sent.reshape(-1,2,7)[:,arm])
    jaw = measured[:,arm*7+6]
    cmd = sent.reshape(-1,14)[:,arm*7+6]
    ref = centers[19,color]
    gap = np.linalg.norm(hand-centers[:,color],axis=1)*1e3
    gap0 = np.linalg.norm(hand-ref,axis=1)*1e3
    cmd_gap = np.linalg.norm(desired-ref,axis=1)*1e3
    close = first(jaw<2.3)
    act = first(cmd<2.3)
    near = first(gap<=40)
    err = (hand[79]-ref)*1e3
    rgb = centers[19,[0,2],:2]
    axis = rgb[0]-rgb[1]
    travel = (hand[79,:2]-hand[19,:2])*1e3
    init = (ref-hand[19])*1e3
    projected = []
    events = Counter()
    for r in seq[4:]:
        if "safety" in r:
            require(len(r["safety"]) == 5, "invalid safety flags")
            for flags in r["safety"]:
                projected.append(bool(flags))
                if isinstance(flags, list):
                    events.update(set(str(v) for v in flags))
    req = [r["requested"] for r in seq[4:] if "requested" in r]
    changed = None
    max_proj = None
    if len(req) == 24:
        requested = np.asarray(req, float)
        require(requested.shape == (24,5,14) and np.isfinite(requested).all(),
                "malformed requested actions")
        delta = np.abs(requested-sent[4:])
        changed = int((np.max(delta,axis=2)>1e-6).sum())
        original = _tcp(requested.reshape(-1,2,7)[:,arm])
        max_proj = float(np.linalg.norm(desired[20:]-original,axis=1).max()*1e3)
    swapped = row["per_color"][COLORS[2-color]]["stable"]
    exclusive = sum(v["stable"] for v in row["per_color"].values())==1
    row.update(
        # Common historical endpoint excludes steps 136-140 even with dense logs.
        final=bool(row["success"] and row["held_at_last"]),
        opposite_only=bool(swapped and exclusive), start_mm=float(gap0[19]),
        reach_closure_mm=float(gap0[79]), end_mm=float(gap0[79]),
        end_xy_mm=float(np.linalg.norm(err[:2])), end_z_mm=float(err[2]),
        at80=bool(gap0[79]<=40), at80_live=bool(gap[79]<=40),
        reached_before_close=bool(gap0[79]<=40), live80_mm=float(gap[79]),
        approach_gain_mm=float(gap0[19]-gap0[79]), min_actual_mm=float(gap[20:].min()),
        min_command_mm=float(cmd_gap[20:].min()), near_step=near,
        ever_near=near is not None, near_by80=bool(near is not None and near<=80),
        tracking_mm=float(np.linalg.norm(desired[20:]-hand[20:],axis=1).mean()*1e3),
        first_cmd=act, first_measured=close, closed=close is not None,
        cmd_early=act is not None and act<=80, early=close is not None and close<=80,
        before_near=close is not None and (near is None or close<near),
        gap_at_close_mm=float(gap[close-1]) if close is not None else None,
        jaw80=float(jaw[79]), jaw95=float(jaw[94]),
        jaw_min_dense=float(jaw[20:].min()), arm_move_mm=float(np.linalg.norm(hand[79]-hand[19])*1e3),
        safety_steps=len(projected), projection_steps=sum(projected),
        clamp=float(np.mean(projected)) if projected else None,
        changed_steps=changed, max_project_mm=max_proj, flags=dict(events),
        idle_mm=float(np.linalg.norm(measured[19:,7*(1-arm):7*(1-arm)+3]
                          -measured[19,7*(1-arm):7*(1-arm)+3],axis=1).max()*1e3),
        axis_xy=axis.tolist(), motion_xy_mm=travel.tolist(), tcp20=hand[19].tolist(),
        tcp80=hand[79].tolist(), init_direction=init.tolist(),
        axis_spacing_mm=float(np.linalg.norm(axis)*1e3))
    return row


def score_job(job, base=Path(".")):
    name = job["name"]
    require(name and Path(name).name == name and name not in (".",".."), "invalid run")
    root = base/"runs"/name
    seeds = job["seeds"]
    n = len(seeds)
    require(n==10 and len(set(seeds))==n and job["arm"]==1 and job["color"] in (0,2)
            and job["packets"]==28, f"{name}: invalid job")
    exitpath = base/"logs"/(name+".exit")
    if exitpath.exists():
        require(exitpath.read_text().strip()=="0", name+": failed run")
    cfg = load(root/"config.json")
    for key in ("seeds","arm","color","mode","packets","label","split","method"):
        if key in cfg and key in job:
            require(cfg[key]==job[key], name+": mismatched "+key)
    results = load(root/"results.json")
    require(len(results)==n, name+": incomplete episode count")
    measured = np.load(root/"measured.npy", allow_pickle=False)
    centers = np.load(root/"centers.npy", allow_pickle=False)
    require(measured.shape==(140,n,14) and centers.shape==(140,n,3,3),
            name+": invalid observation/physics history")
    slots = [[] for _ in seeds]
    with (root/"trace.jsonl").open(encoding="utf8") as f:
        for item in map(json.loads,f):
            i = item["i"]
            require(i in range(n) and item["q"]==len(slots[i]), name+": discontinuous trace")
            slots[i].append(item)
    for i, (s, trace, result) in enumerate(zip(seeds, slots, results)):
        require(len(trace)==28 and result["steps"]==140 and result["seed"]==s
                and result["i"]==i and result.get("probe",True)
                and not result.get("done",False) and not result.get("timed",False),
                f"{name}: slot {i} incomplete, reset, or mismatched")
        c, a = job["color"],job["arm"]
        require(all(r["arm"]==a for r in trace[4:]),name+": wrong arm")
        if job["label"]!="Swap":
            require(all(r["color"]==c for r in trace[4:]),name+": wrong assigned colour")
        poses = np.asarray([trace[4]["objects"][k+"_brick"][:7] for k in COLORS])
        require(poses.shape==(3,7) and np.isfinite(poses).all(),name+": invalid settled poses")
        r = episode(trace, measured[:,i], centers[:,i], a, c)
        r.update(seed=s, i=i, slot=i, label=job["label"], run=name, mode=job["mode"],
                 method=job.get("method"), steps=140, observed_color=trace[4]["color"])
        yield r, poses


def settled(poses):
    """Max pairwise position and antipodal quaternion difference for all methods."""
    out = []
    for seed in sorted(poses):
        a = np.asarray(poses[seed],float)
        p, q = a[:,:,:3], a[:,:,3:7]
        norm = np.linalg.norm(q,axis=2,keepdims=True)
        require(np.all(norm>1e-8),"invalid orientation")
        q = q/norm
        dots = np.einsum("ikd,jkd->ijk",q,q)
        angle = float(np.rad2deg(2*np.arccos(np.clip(np.abs(dots),0,1))).max())
        mm = float(np.linalg.norm(p[:,None]-p[None,:],axis=-1).max()*1e3)
        out.append(dict(seed=seed,n=len(a),mm=mm,deg=angle,matched=mm<=.01 and angle<=.01))
    return out

def exact_flip(delta):
    """Swap method labels for a whole root at once. Unit = signed # extra wins."""
    mass = Counter({0: 1})
    for x in map(int, delta):
        if x:
            nxt = Counter()
            for total, n in mass.items():
                nxt[total+x] += n
                nxt[total-x] += n
            mass = nxt
    observed = abs(sum(delta))
    return sum(n for k, n in mass.items() if abs(k) >= observed)/sum(mass.values())


def paired(candidate, control, draws=20000):
    """Complete, paired red+green trials. Jointly bootstrap by root layout."""
    if not candidate or set(candidate) != set(control):
        raise ValueError("different or empty pairing keys")
    roots = sorted(set(s for s,c in candidate))
    if set(candidate) != {(s,c) for s in roots for c in (0,2)}:
        raise ValueError("required red/green pair missing or extra colour")
    def binary(grid):
        x = np.array([[grid[s,c] for c in (0,2)] for s in roots])
        if not np.isin(x, (0,1)).all():
            raise ValueError("nonbinary outcome")
        return x.astype(int)
    a, b = binary(candidate), binary(control)
    diff = a-b
    by_root = diff.sum(1)
    d = 50.*by_root
    both = np.all(a,axis=1).astype(int)-np.all(b,axis=1).astype(int)
    index = np.random.default_rng(53001).integers(len(roots),size=(draws,len(roots)))
    def ci(values):
        if np.ptp(values) == 0:
            return None
        return np.percentile(values[index].mean(1),[2.5,97.5]).tolist()
    return dict(layouts=len(roots), n=len(candidate), gain=int((diff>0).sum()),
                loss=int((diff<0).sum()), joint_win=int((a*b).sum()),
                joint_loss=int(((1-a)*(1-b)).sum()), pp=float(d.mean()), ci95_pp=ci(d),
                p_flip=exact_flip(by_root.tolist()),
                both_gain=int((both>0).sum()), both_loss=int((both<0).sum()),
                both_pp=float(both.mean()*100), both_ci95_pp=ci(100.*both))

def prepare_groups(rows):
    data = defaultdict(dict)
    for r in rows:
        key = r["seed"],r["color"]
        label = r["label"]
        require(key not in data[label],f"{label} duplicate {key}")
        data[label][key] = r
    require(bool(data),"empty experiment")
    roots = sorted({s for s,c in next(iter(data.values()))})
    wanted = {(s,c) for s in roots for c in (0,2)}
    for label,group in data.items():
        require(set(group)==wanted,label+": incomplete panel")
    return roots, data


def response(label, seed, red, green):
    # Pair the two actual rollouts of a layout. A positive projection means
    # their net motions differ in the expected direction, not that either hit.
    axis = (np.asarray(red["axis_xy"])+np.asarray(green["axis_xy"]))/2
    spacing = np.linalg.norm(axis)
    diff = np.subtract(red["motion_xy_mm"],green["motion_xy_mm"])
    along = float(diff@(axis/spacing)) if spacing>=.001 else None
    return dict(label=label,seed=seed,red=red["success"],green=green["success"],
                both=red["success"] and green["success"],axis_mm=float(1000*spacing),
                delta_mm=float(np.linalg.norm(diff)),along_mm=along,
                positive=along>0. if along is not None else None)


def summarize(rs, pairs):
    def count(k):
        return sum(bool(r[k]) for r in rs)
    def med(k):
        return median([r[k] for r in rs])
    steps = sum(r["safety_steps"] for r in rs)
    flags = Counter()
    for r in rs:
        flags.update(r["flags"])
    along = [p["along_mm"] for p in pairs if p["along_mm"] is not None]
    return dict(n=len(rs), wins=count("success"), layouts=len(pairs),
                red=sum(p["red"] for p in pairs),green=sum(p["green"] for p in pairs),
                both=sum(p["both"] for p in pairs), opposite_only=count("opposite_only"),
                wrong=count("wrong"), multi=count("multi"), slip=count("slip"),
                lift_only=count("lift_only"), final=count("final"), held_at_last=count("held_at_last"),
                lost_after_success=sum(r["success"] and not r["held_at_last"] for r in rs),
                closed=count("closed"), early=count("early"), cmd_early=count("cmd_early"),
                before_near=count("before_near"), first_step=med("first_measured"),
                gap_at_close_mm=med("gap_at_close_mm"), jaw80=med("jaw80"), jaw95=med("jaw95"),
                at80=count("at80"), at80_live=count("at80_live"),
                ever_near=count("ever_near"), near_by80=count("near_by80"),
                near_mm=med("min_actual_mm"), end_mm=med("end_mm"), end_xy_mm=med("end_xy_mm"),
                end_z_mm=med("end_z_mm"), gain_mm=med("approach_gain_mm"),
                lift_mm=med("lift_mm"), idle_mm=med("idle_mm"), tracking_mm=med("tracking_mm"),
                safety_steps=steps, projection_steps=sum(r["projection_steps"] for r in rs),
                clamp=sum(r["projection_steps"] for r in rs)/steps if steps else None,
                changed_steps=sum(r["changed_steps"] or 0 for r in rs)
                    if all(r["changed_steps"] is not None for r in rs) else None,
                flags=dict(flags), direction_n=len(along),direction_correct=sum(a>0 for a in along),
                median_along_mm=median(along),mean_along_mm=float(np.mean(along)) if along else None,
                median_response_mm=median([p["delta_mm"] for p in pairs]))


def holm(pvalues):
    keys = sorted(pvalues,key=pvalues.get)
    out = {}
    top = 0.
    for i,key in enumerate(keys):
        top = max(top,(len(keys)-i)*pvalues[key])
        out[key] = min(1.,top)
    return out


def compare(groups, draws=DRAWS):
    effects = {}
    for a,b in PAIRS:
        if a not in groups or b not in groups:
            continue
        def contrast(field):
            return paired(*({k:v[field] for k,v in groups[g].items()} for g in (a,b)),draws=draws)
        d = contrast("success")
        d["at80"] = contrast("at80")
        d["final"] = contrast("final")
        d["early"] = contrast("early")
        key = a+"-"+b
        d["primary"] = key in PRIMARY
        effects[key] = d
    adjusted = holm({k:r["p_flip"] for k,r in effects.items() if r["primary"]})
    for k,row in effects.items():
        row["p_holm"] = adjusted.get(k)
    return effects


def csv_table(path, rows):
    if not rows:
        return
    keys = [k for k in rows[0] if all(not isinstance(r.get(k),(dict,list)) for r in rows)]
    with path.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit(tag="v052p", base=Path("."), draws=DRAWS):
    require(tag.replace("_","").isalnum(),"invalid tag")
    base = Path(base)
    cfg = load(base/"logs"/(tag+"_plan.json"))
    jobs = [j for j in cfg["jobs"] if j["split"]=="test"]
    require(len({j["name"] for j in jobs})==len(jobs) and jobs, "duplicate or empty test jobs")
    if "split" in cfg:
        sec = cfg["split"]
        ids = list(sec["test"])
        require(len(set(ids))==len(ids)==N_ROOTS and
                set(ids)=={s for j in jobs for s in j["seeds"]},"test panel differs from manifest")
        require(not set(ids).intersection(sec["train"]+sec["val"]), "overlapping study layouts")
    poses = defaultdict(list)
    rows = []
    for job in jobs:
        for r,p in score_job(job,base):
            rows.append(r)
            poses[r["seed"]].append(p)
    roots, groups = prepare_groups(rows)
    require(len(roots)==N_ROOTS,"expected 20 paired roots")
    require(all(len({g[s,c]["slot"] for g in groups.values() for c in (0,2)})==1
                for s in roots),"slot mismatch")
    starts = settled(poses)
    matched = {r["seed"] for r in starts if r["matched"]}
    summary = {}
    pairs = []
    for label,group in groups.items():
        sub = [response(label,s,group[s,0],group[s,2]) for s in roots]
        pairs.extend(sub)
        metrics = summarize(list(group.values()),sub)
        metrics.update(matched_n=len(matched)*2,
                       matched_wins=sum(v["success"] for (s,c),v in group.items() if s in matched))
        summary[label] = metrics
    effects = compare(groups,draws)
    results = dict(tag=tag, n=len(rows), layouts=len(roots), n_matched=len(matched),
                   summary=summary, effects=effects, settled=starts, responses=pairs, rows=rows,
                   protocol=dict(split="simulation test only", target="assigned colour, including Swap",
                       score="V0.5.1 measured TCP and centre, steps 21..135, exclusive 15-step hold",
                       final="success and target at step 135", early="measured jaw <2.3 at any step 21..80",
                       at80="step 80 TCP within 40 mm of step 20 target centre",
                       response="(net motion red minus green, step 20 to 80) projected on mean settled red-green XY axis",
                       near="dense steps 21..140 vs moving target", safety="fraction of logged steps flagged",
                       inference="paired layout bootstrap, pointwise 95%, null when degenerate; exact two-sided within-layout sign swaps for success, Holm across primary success contrasts",
                       bootstrap_draws=draws,bootstrap_seed=53001))
    directory = base/"runs"/(tag+"_report")
    directory.mkdir(exist_ok=True)
    csv_table(directory/"scores.csv",rows)
    csv_table(directory/"responses.csv",pairs)
    csv_table(directory/"settled.csv",starts)
    csv_table(directory/"summary.csv",[dict(label=k,**v) for k,v in summary.items()])
    csv_table(directory/"effects.csv",[dict(contrast=k,**v,ci95_low=(v["ci95_pp"] or [None,None])[0],
                                          ci95_high=(v["ci95_pp"] or [None,None])[1]) for k,v in effects.items()])
    (directory/"scores.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n",encoding="utf8")
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag",default="v052p")
    out = audit(parser.parse_args().tag)
    print("TEST",out["n"],"settled",out["n_matched"],"/",out["layouts"])
    for label,s in out["summary"].items():
        print(label,"wins",s["wins"],"/",s["n"],"both",s["both"],"at80",s["at80"],
              "wrong",s["wrong"],"early",s["early"],"median signed response",s["median_along_mm"])
    for label,d in out["effects"].items():
        print(label,"pp",d["pp"],"95%",d["ci95_pp"],"p_holm",d["p_holm"])
