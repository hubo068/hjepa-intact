"""CPU-only audit of the green pickup replays. Run from the A10 project root.

All times are one-based post-step indices. The historical run did not store IK
joint targets. Never fill those fields with measurements from a later replay.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from score51 import _tcp

RUN = Path("runs")
OUT = RUN / "v054s2_forkaudit"
CASES = (32151236, 32286599, 33327641, 33339227)
BRANCHES = ("issued", "still_left", "minus_edge", "anchor", "rotation", "both", "repeat")
STEPS = np.arange(371, 416)
J3, J4 = -2.792, 1.571
# Historical replay before the optional match58 dispatch was added.
REPLAY_SHA = "5b4b8d81b225818085e40665645f7f5320441a7fc111cf03ca2dc6da8102066a"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(x):
    return np.linalg.norm(x, axis=-1) * 1000.


def tcp(arm):
    return _tcp(np.asarray(arm, float).reshape(-1, 7)).reshape(*arm.shape[:-1], 3)


def center(data):
    # Same convention as measure57.xyz and continuity57. Historical arrays
    # originate at the brick base. Apply the centre offset in its local frame.
    x = np.asarray(data, float).reshape(-1, 10)
    p = x[:, :3] + Rotation.from_quat(x[:, 3:7]).apply([0, 0, .020])
    return p.reshape(*data.shape[:-1], 3)


def first(mask):
    idx = np.flatnonzero(mask)
    return int(STEPS[idx[0]]) if len(idx) else None


def scalar(x):
    return x.item() if isinstance(x, np.generic) else x


def validate_commands(src, cmd, rolls):
    sent = cmd[370:415]
    corr = np.zeros((*sent.shape[:2], 3))
    with (src / "trace.jsonl").open() as f:
        for row in map(json.loads, f):
            t = 5 * row["q"] - 370
            if not 0 <= t < 45:
                continue
            for part in row["meta"]["active"]:
                if part["c"] == 2 and "edge" in part:
                    corr[t:t+5, row["i"]] = np.asarray(part["edge"]["profile_mm"]) / 1000
    for key, r in rolls.items():
        y = r["cmd"]
        if key in ("issued", "repeat"):
            require(np.array_equal(y, sent) and not r["flags"].any(), key)
            continue
        # Independent check in TCP space. Safety-limited steps may differ and
        # are counted explicitly. Check unaffected arm channels separately.
        free = ~r["flags"]
        expect = sent.copy()
        xyz = tcp(sent[:, :, 7:])
        if key == "still_left":
            expect[:, :, :7] = cmd[369, :, :7]
        if key == "minus_edge":
            xyz -= corr
        if key in ("anchor", "both"):
            xyz[20:] = tcp(cmd[389, :, 7:])
        if key in ("rotation", "both"):
            expect[:, :, 10:13] = cmd[369, :, 10:13]
        np.testing.assert_allclose(y[free][:, :7], expect[free][:, :7], rtol=0, atol=1e-7)
        np.testing.assert_allclose(y[free][:, 10:], expect[free][:, 10:], rtol=0, atol=1e-7)
        np.testing.assert_allclose(tcp(y[:, :, 7:])[free], xyz[free], rtol=0, atol=1e-7)


def drift(ref, rep, brick, green, slot):
    out = {}
    for step in (20, 370):
        def objects(d):
            return center(d["objects"][step-1, slot, brick])
        delta = norm(objects(ref)-objects(rep))
        out[f"bricks_max_{step}_mm"] = delta.max()
        out[f"green_{step}_mm"] = delta[brick.index(green)]
        for k, name in ((0, "left"), (7, "right")):
            def pad(d):
                return tcp(d["arm"][step-1, slot, k:k+7])
            out[f"{name}_{step}_mm"] = norm(pad(ref)-pad(rep))
        out[f"joints_max_{step}_rad"] = abs(ref["joints"][step-1, slot]-rep["joints"][step-1, slot]).max()
    return out


def describe(group, seed, slot, key, r, joint, green, z0, timeline):
    ids = [joint.index(f"right_arm_joint{k}") for k in (3, 4)]
    q = r["joints"][:, slot][:, ids].astype(float)
    aim = r["joint_target"][:, slot][:, ids].astype(float) if "joint_target" in r else None
    actual = tcp(r["arm"][:, slot, 7:])
    sent = tcp(r["cmd"][:, slot, 7:])
    brick = center(r["objects"][:, slot, green])
    hand, command, block = [(a[:, 2]-z0) * 1000 for a in (actual, sent, brick)]
    gap = norm(brick-actual)
    held = (gap < 40) & (block >= 20)
    # Common, unadjusted 10 mm drop criterion for hand and command.
    def drop(heights):
        return first(np.maximum.accumulate(heights) - heights >= 10.)
    fall = drop(hand)
    delayed = drop(command)
    close3, close4 = q[:, 0]-J3, J4-q[:, 1]
    info = dict(group=group, slot=slot, seed=seed, focus=seed in CASES, branch=key)
    at = fall-371 if fall else None
    stats = dict(**info, first_hand_drop=fall, first_command_drop=delayed,
                 lag_steps=delayed-fall if delayed and fall else None,
                 tip_at_drop_mm=hand[at] if fall else None, cmd_at_drop_mm=command[at] if fall else None,
                 first_j3_near=first(close3 <= .020), first_j4_near=first(close4 <= .020),
                 j3_margin_at_drop=close3[at] if fall else None, j4_margin_at_drop=close4[at] if fall else None,
                 min_j3_margin=close3.min(), min_j4_margin=close4.min(),
                 min_target_j3_margin=(aim[:, 0]-J3).min() if aim is not None else None,
                 min_target_j4_margin=(J4-aim[:, 1]).min() if aim is not None else None,
                 first_target_j3_beyond=first(aim[:, 0]<J3-.020) if aim is not None else None,
                 first_target_j4_beyond=first(aim[:, 1]>J4+.020) if aim is not None else None,
                 max_q_error_rad=abs(q-aim).max() if aim is not None else None,
                 tail15=held[-15:].all(), tail15_pass_steps=held[-15:].sum(),
                 any15=np.convolve(held.astype(int), np.ones(15), "valid").max() == 15,
                 tail_min_block_mm=block[-15:].min(), end_block_mm=block[-1],
                 end_tip_mm=hand[-1], end_gap_mm=gap[-1],
                 max_gap_mm=gap.max(), max_cmd_minus_tip_mm=(command-hand).max(),
                 limited=r["flags"][:, slot].sum() if "flags" in r else None)
    if seed in CASES and key in ("original", "issued", "repeat"):
        for i, step in enumerate(STEPS):
            timeline.append(dict(**info, step=step, command_mm=command[i], tip_mm=hand[i], block_mm=block[i],
                                 gap_mm=gap[i], j3=q[i, 0], j4=q[i, 1], j3_margin=close3[i], j4_margin=close4[i],
                                 j3_target=aim[i, 0] if aim is not None else None,
                                 j4_target=aim[i, 1] if aim is not None else None))
    return stats, actual, brick, q


def batch(group, comparison, rows, timeline):
    d = RUN / f"v054s2_g{group}_00_fork"
    require((Path("logs") / (d.name+".exit")).read_text().strip() == "0", d)
    cfg = read(d / "config.json")
    job = cfg["job"]
    src = RUN / job["reference"]
    old = read(src / "config.json")
    seeds, objs = job["seeds"], cfg["objects"]
    require(len(seeds) == 10 and old["job"]["seeds"] == seeds, "layout mismatch")
    require(cfg["joint"] == old["joint_names"] and objs == old["objects"], "slot map")
    require(old["job"]["policy"]["start"][2] == 56 and old["job"]["policy"]["net"], "clock")
    require(sha(src/"state.npz") == job["sha256"] and REPLAY_SHA == cfg["src_hash"], "source")
    require(tuple(job["branches"]) == BRANCHES, "branch order")
    ref, prefix, fork = (load(p) for p in (src/"state.npz", d/"before.npz", d/"fork.npz"))
    require(prefix["arm"].shape == (370, len(seeds), 14), "prefix size")
    require(not prefix["done"].any() and not ref["done"][:415].any(), "early reset")
    for field, fk in (("joints", "articulation.robot.joint_position"), ("joint_target", "robot_qref")):
        np.testing.assert_allclose(prefix[field][-1], fork[fk], atol=1e-6, rtol=0.)
    require(np.all(fork["episode"] == 370), "fork step")
    err, rolls = {}, {}
    for key in BRANCHES:
        snapshot = load(d / (key+".npz"))
        require(snapshot.keys() == fork.keys(), key)
        err[key] = max(float(abs(snapshot[k]-fork[k]).max()) for k in fork)
        require(err[key] <= 1.e-4, key)
        r = rolls[key] = load(d / (key+"_roll.npz"))
        require(r["arm"].shape == r["cmd"].shape == (45, 10, 14), key)
        require(not r["done"].any() and all(np.isfinite(v).all() for v in r.values()), key)
    validate_commands(src, ref["commands"], rolls)
    old_roll = {k: ref[k][370:415] for k in ("arm", "objects", "joints")}
    old_roll["cmd"] = ref["commands"][370:415]
    green = objs.index("green_brick")
    brick = [i for i, n in enumerate(objs) if n.endswith("_brick")]
    for i, seed in enumerate(seeds):
        entry = dict(group=group, slot=i, seed=seed, focus=seed in CASES, **drift(ref, prefix, brick, green, i))
        entry["local_match"] = max(entry[k] for k in ("green_20_mm", "green_370_mm", "right_370_mm")) <= 1.
        result = {}
        for key, r in dict(original=old_roll, **rolls).items():
            z0 = center((ref if key == "original" else prefix)["objects"][19, i, green])[2]
            rec, tip, center_path, q = describe(group, seed, i, key, r, cfg["joint"], green, z0, timeline)
            result[key] = rec, tip, center_path, q
        for key, (rec, tip, cp, q) in result.items():
            issue, t, b, joint = result["issued"]
            rec["local_match"] = entry["local_match"]
            rec["tip_vs_issued_max_mm"] = norm(tip-t).max()
            rec["green_vs_issued_max_mm"] = norm(cp-b).max()
            rec["joint34_vs_issued_max_rad"] = abs(joint-q).max()
            rec["right_command_change_max_mm"] = norm(tcp(rolls["issued"]["cmd"][:, i, 7:]) -
                tcp((old_roll if key == "original" else rolls[key])["cmd"][:, i, 7:])).max()
            if key in ("original", "repeat"):
                entry[key+"_tip_max_mm"] = rec["tip_vs_issued_max_mm"]
                entry[key+"_green_max_mm"] = rec["green_vs_issued_max_mm"]
                entry[key+"_joint34_max_rad"] = rec["joint34_vs_issued_max_rad"]
                entry[key+"_same_tail"] = issue["tail15"] == rec["tail15"]
            if key == "issued":
                entry["issued_tail15"] = issue["tail15"]
                entry["repeat_tail15"] = result["repeat"][0]["tail15"]
                entry["both_tail15"] = result["both"][0]["tail15"]
            rows.append(rec)
        comparison.append(entry)
    return dict(reference=src.name, sha256=job["sha256"], replay_source=cfg["src_hash"],
                restore_max_abs=err, hashes={p.name:sha(p) for p in sorted(d.glob("*.npz"))})


def aggregate(rows):
    issued = {r["seed"]:r for r in rows if r["branch"] == "issued"}
    repeat = {r["seed"]:r for r in rows if r["branch"] == "repeat"}
    summary = {}
    for key in ("original", *BRANCHES):
        a = [r for r in rows if r["branch"] == key]
        summary[key] = dict(n=len(a), any15=sum(int(r["any15"]) for r in a),
                            tail15=sum(int(r["tail15"]) for r in a),
                            tail_pass_seeds=[r["seed"] for r in a if r["tail15"]],
                            gains_vs_issued=[r["seed"] for r in a if r["tail15"] and not issued[r["seed"]]["tail15"]],
                            losses_vs_issued=[r["seed"] for r in a if not r["tail15"] and issued[r["seed"]]["tail15"]],
                            gains_vs_repeat=[r["seed"] for r in a if r["tail15"] and not repeat[r["seed"]]["tail15"]],
                            losses_vs_repeat=[r["seed"] for r in a if not r["tail15"] and repeat[r["seed"]]["tail15"]],
                            limited_steps=sum(int(r["limited"] or 0) for r in a),
                            hand_drop_count=sum(r["first_hand_drop"] is not None for r in a),
                            drop_and_j3_near=sum(r["first_hand_drop"] is not None and r["first_j3_near"] is not None for r in a),
                            j3_near_by_drop=sum((r["first_j3_near"] or 999) <= (r["first_hand_drop"] or 0) for r in a),
                            j3_target_beyond_count=None if key == "original" else sum(r["first_target_j3_beyond"] is not None for r in a),
                            j3_near_count=sum(r["first_j3_near"] is not None for r in a),
                            j4_near_count=sum(r["first_j4_near"] is not None for r in a))
    return summary


def main():
    comparison, rows, timeline = [], [], []
    jobs = [batch(g, comparison, rows, timeline) for g in (0, 1)]
    seeds = set(r["seed"] for r in comparison)
    require(len(seeds) == 20 and set(CASES) <= seeds and len(rows) == 160 and len(timeline) == 540, "panel")
    checks = {}
    for k in comparison[0]:
        if k.endswith(("_mm", "_rad")):
            v = np.array([r[k] for r in comparison])
            checks[k] = dict(median=float(np.median(v)), max=float(v.max()), over_1mm=int((v>1).sum()) if k.endswith("_mm") else None)
    focus = [r for r in rows if r["focus"] and r["branch"]=="original"]
    at_drop = [r for r in timeline if r["branch"]=="issued" and any(
        r["seed"] == f["seed"] and r["step"] == f["first_hand_drop"] for f in focus)]
    require(len(at_drop)==4, "matched drop observations")
    summary = dict(jobs=jobs, script_sha256=sha(Path(__file__)), diagnostics=checks,
                   definitions=dict(steps="One-based. Prefix 1..370, replay 371..415. TCP and poses post-step.",
                     tail15="All steps 401..415 green brick centre >=20 mm over its step 20 and right TCP gap <40 mm.",
                     any15="At least 15 consecutive eligible steps within 371..415.",
                     drop="First >=10 mm descent from running peak during 371..415. Same rule for issued height.",
                     limit="Signed distance to nominal j3=-2.792, j4=1.571 rad. Near <=0.020 rad, including overshoot.",
                     beyond="IK target more than 0.020 rad beyond nominal limits, recorded only in replay.",
                     local_match="Post-hoc sensitivity only. Green at 20/370 and right pad at 370 each within 1 mm of historical run. Other objects and velocity may differ.",
                     drift="Euclidean position differences. Original and repeat each compared against issued, never paired across slots.",
                     caveat="Fixed original Cartesian commands, not a closed loop. PhysX solver caches not restored. Original joint targets unavailable. No transfer after 415."),
                   focus_original=focus, focus_issued_at_original_drop=at_drop,
                   panels={k:aggregate(sel) for k,sel in (("all", rows), ("focus", [r for r in rows if r["focus"]]),
                            ("others", [r for r in rows if not r["focus"]]),
                            ("local_match", [r for r in rows if r["local_match"]]),
                            ("focus_local_match", [r for r in rows if r["local_match"] and r["focus"]]))})
    out = json.dumps(summary, default=scalar, indent=2, allow_nan=False)
    OUT.mkdir(exist_ok=True)
    for name, table in (("alignment",comparison), ("branches", rows), ("timeline", timeline)):
        with (OUT/(name+".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys())
            writer.writeheader()
            for r in table:
                writer.writerow({k:round(float(x), 7) if isinstance(x, (float, np.floating)) else scalar(x) for k,x in r.items()})
    (OUT/"summary.json").write_text(out+"\n")
    print("Checked", len(comparison), "layouts,", len(rows), "rolls,", len(timeline), "timeline rows")
    print(json.dumps(checks))
    print("Issued at original drop",json.dumps(at_drop, default=scalar))
    for key,p in summary["panels"].items():
        print(key, "N", p["issued"]["n"], "any15,tail15,drop,j3near,j3near_by_drop,target3beyond",
              [(k, r["any15"], r["tail15"], r["hand_drop_count"], r["j3_near_count"],
                r["j3_near_by_drop"], r["j3_target_beyond_count"]) for k,r in p.items()])


if __name__ == "__main__":
    main()
