"""Separate CPU audit for match58's t=300 reconstruction of batch g1.

Read the saved branch snapshots and measurements, never rewrite the first panel.
Run 'python -B src/matchaudit58.py' from the A10 project root after g1_02 exits.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from forkaudit58 import (RUN, OUT, J3, J4, CASES, center, describe, load, norm,
                         read, require, scalar, sha, tcp, validate_commands)

HERE = OUT / "matched"
DATA = RUN / "v054s2_g1_02_fork"
PRIMARY = 32286599
BRANCHES = ("issued", "still_left", "anchor", "rotation", "both", "repeat")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow({k:round(x, 8) if isinstance(x, (float, np.floating)) else scalar(x)
                        for k,x in row.items()})


def angles(a, b):
    return np.rad2deg((a*b.inv()).magnitude())


def alignment(i, seed, original, pre, g, ids, prior):
    orig = original["objects"][300:370, i, g].astype(float)
    new = pre["objects"][:, i, g].astype(float)
    oldtip = tcp(original["arm"][300:370, i, 7:])
    newtip = tcp(pre["arm"][:, i, 7:])
    tip = norm(oldtip-newtip)
    hand_rel = norm((oldtip-center(orig))-(newtip-center(new)))
    d = norm(center(orig)-center(new))
    angle = angles(Rotation.from_quat(orig[:,3:7]), Rotation.from_quat(new[:,3:7]))
    pad_angle = angles(Rotation.from_euler("xyz", original["arm"][300:370,i,10:13]),
                       Rotation.from_euler("xyz", pre["arm"][:,i,10:13]))
    joint = abs(original["joints"][300:370, i]-pre["joints"][:, i]).astype(float)
    speed = norm(orig[:, 7:10]-new[:, 7:10])
    return dict(slot=i, seed=seed, focus=seed in CASES, green_370_first_round_mm=float(prior["green_370_mm"]),
                green_301_mm=d[0], green_370_mm=d[-1], right_370_mm=tip[-1],
                gap_original_370_mm=norm(oldtip[-1]-center(orig[-1])),
                gap_replay_370_mm=norm(newtip[-1]-center(new[-1])),
                hand_relative_370_mm=hand_rel[-1], green_rot_370_deg=angle[-1],
                hand_rot_370_deg=pad_angle[-1], green_velocity_error_370_mm_s=speed[-1],
                joints_370_max_rad=joint[-1].max(), j3_370_rad=joint[-1,ids[0]], j4_370_rad=joint[-1,ids[1]],
                green_301_370_max_mm=d.max(), right_301_370_max_mm=tip.max(),
                joints_301_370_max_rad=joint.max(), green_301_370_max_deg=angle.max(),
                local_match=max(d[-1],tip[-1])<=1.)


def trace(rows, data, seed, name, slot, g, ids, z0, start):
    tip = tcp(data["arm"][:, slot, 7:])
    cmd = tcp(data["cmd"][:, slot, 7:])
    block = center(data["objects"][:, slot, g])
    q = data["joints"][:, slot][:,ids].astype(float)
    target = data.get("joint_target")
    for i,(x,y,b) in enumerate(zip(tip,cmd,block)):
        v = target[i,slot,ids] if target is not None else (None,None)
        rows.append(dict(seed=seed, branch=name, step=start+i, command_mm=(y[2]-z0)*1000,
                         tip_mm=(x[2]-z0)*1000, block_mm=(b[2]-z0)*1000, gap_mm=norm(x-b),
                         j3=q[i,0], j4=q[i,1], j3_target=v[0], j4_target=v[1],
                         j3_margin=q[i,0]-J3, j4_margin=J4-q[i,1],
                         limited=data["flags"][i,slot] if "flags" in data else None))


def panel(rows):
    result = {}
    for key in ("original",*BRANCHES):
        r = [v for v in rows if v["branch"] == key]
        result[key] = dict(n=len(r), any15=sum(int(x["any15"]) for x in r),
                          tail15=sum(int(x["tail15"]) for x in r),
                          tail_pass_seeds=[x["seed"] for x in r if x["tail15"]],
                          j3_near=sum(x["first_j3_near"] is not None for x in r),
                          j4_near=sum(x["first_j4_near"] is not None for x in r),
                          hand_drop=sum(x["first_hand_drop"] is not None for x in r),
                          limited_steps=sum(int(x["limited"] or 0) for x in r))
    for key, entry in result.items():
        for base in ("issued","repeat"):
            a,b = (set(result[k]["tail_pass_seeds"]) for k in (key,base))
            entry["gain_vs_"+base] = sorted(a-b)
            entry["loss_vs_"+base] = sorted(b-a)
    return result


def clip(data, begin, end):
    return dict(cmd=data["commands"][begin:end], **{k:data[k][begin:end] for k in ("arm","joints","objects")})


def main():
    require((Path("logs") / (DATA.name+".exit")).read_text().strip() == "0", "incomplete simulation")
    frozen = {p.name:sha(p) for p in OUT.glob("*.*") if p.is_file()}
    first = read(OUT/"summary.json")
    require(first["script_sha256"]==sha(Path("src/forkaudit58.py")), "measurement changed")
    prior = {int(r["seed"]):r for r in read_csv(OUT/"alignment.csv") if r["group"]=="1"}
    cfg = read(DATA/"config.json")
    j = cfg["job"]
    src = RUN/j["reference"]
    old = read(src/"config.json")
    seeds = j["seeds"]
    require(j == read(Path("logs/v054s2_g1_02.json")) and j["match"] and tuple(j["branches"]) == BRANCHES, j)
    require(seeds == old["job"]["seeds"] and len(set(seeds)) == 10 and set(seeds)==set(prior), "panel mismatch")
    require(j["sha256"] == sha(src/"state.npz") == first["jobs"][1]["sha256"], "not the same history")
    require(cfg["objects"]==old["objects"] and cfg["joint"]==old["joint_names"], "state ordering")
    require(old["job"]["policy"]["start"][2]==56, "skill time")
    g = cfg["objects"].index("green_brick")
    ids = [cfg["joint"].index("right_arm_joint"+str(k)) for k in (3,4)]
    orig, pre, fork = load(src/"state.npz"), load(DATA/"before.npz"), load(DATA/"fork.npz")
    require(pre["arm"].shape==(70,10,14) and not pre["done"].any() and not orig["done"][:415].any(), "prefix")
    require(np.all(fork["episode"]==370), "wrong fork time")
    for k,m in (("joints","articulation.robot.joint_position"), ("joint_target","robot_qref")):
        np.testing.assert_allclose(pre[k][-1],fork[m],rtol=0,atol=1.e-6)
    err, rolls = {}, {}
    for k in BRANCHES:
        snap = load(DATA/(k+".npz"))
        require(snap.keys()==fork.keys(), k)
        err[k] = max(float(abs(v-fork[n]).max()) for n,v in snap.items())
        require(err[k] <= 1.e-4, k)
        r = rolls[k] = load(DATA/(k+"_roll.npz"))
        require(r["cmd"].shape==r["arm"].shape==(45,10,14) and not r["done"].any(), k)
        require(all(np.isfinite(v).all() for v in r.values()), k)
    validate_commands(src,orig["commands"],rolls)
    matches, rows, times = [], [], []
    old_branch = clip(orig,370,415)
    issued = rolls["issued"]
    for i,s in enumerate(seeds):
        require(int(prior[s]["slot"])==i, "slot mismatch")
        z0 = center(orig["objects"][19,i,g])[2]
        m = alignment(i,s,orig,pre,g,ids,prior[s])
        matches.append(m)
        if s==PRIMARY:
            trace(times,clip(orig,300,370),s,"original_prefix",i,g,ids,z0,301)
            # Prefix commands are the saved source requests, not independently recaptured.
            trace(times,dict(**pre,cmd=orig["commands"][300:370]),s,"matched_prefix",i,g,ids,z0,301)
        for k,d in dict(original=old_branch, **rolls).items():
            if s==PRIMARY:
                trace(times,d,s,k,i,g,ids,z0,371)
            rec,tip,b,q = describe(1,s,i,k,d,cfg["joint"],g,z0,[])
            actual = tcp(issued["arm"][:, i, 7:])
            command = tcp(d["cmd"][:, i, 7:])
            right_angles = Rotation.from_euler("xyz",d["cmd"][:,i,10:13])
            measured = Rotation.from_euler("xyz",d["arm"][:,i,10:13])
            rec.update(local_match=m["local_match"],tip_vs_issued_max_mm=norm(tip-actual).max(),
                 green_vs_issued_max_mm=norm(b-center(issued["objects"][:, i,g])).max(),
                 j34_vs_issued_max_rad=abs(q-issued["joints"][:,i][:,ids]).max(),
                 right_cmd_max_change_mm=norm(command-tcp(issued["cmd"][:,i,7:])).max(),
                 right_cmd_max_change_deg=angles(right_angles,Rotation.from_euler("xyz",issued["cmd"][:,i,10:13])).max(),
                 left_cmd_max_change_mm=norm(tcp(d["cmd"][:,i,:7])-tcp(issued["cmd"][:,i,:7])).max(),
                 tip_peak_drop_mm=(np.maximum.accumulate(tip[:,2])-tip[:,2]).max()*1000,
                 cmd_peak_drop_mm=(np.maximum.accumulate(command[:,2])-command[:,2]).max()*1000,
                 peak_orientation_tracking_deg=angles(measured,right_angles).max())
            rows.append(rec)
    require(len(rows)==70 and len(times)==455 and len(matches)==10, "result size")
    primary = next(m for m in matches if m["seed"]==PRIMARY)
    details = [r for r in rows if r["seed"]==PRIMARY]
    original_drop = details[0]["first_hand_drop"]
    result = dict(reference=j["reference"], sha256=j["sha256"], job=DATA.name, branches=BRANCHES,
                  first_panel_sha256=frozen, restored_max_abs=err,
                  inputs={p.name:sha(p) for p in sorted(DATA.glob("*.npz"))},
                  source_at_audit={k:sha(Path("src")/k) for k in ("forkaudit58.py","matchaudit58.py","match58.py","replay58.py")},
                  definitions=dict(first["definitions"], steps="Post-step, one-based. Historical t300 poses restored with zero velocities. Reapply commands 301..370. Branch 371..415.",
                    tail15="Green above the historical step-20 centre by >=20 mm and right TCP gap <40 mm for every step 401..415.",
                    local_match="Green centre and right TCP within 1 mm of historical t370, both conditions. No t20 reconstruction.",
                    caveat="Secondary panel of the same ten seeds. Not independent. Historical velocities, controller state and contact cache not fully restored. The 70-prefix commands are inferred from the source code and history. No new control policy, no transport after t415."),
                  primary=primary, primary_detail=details,
                  primary_at_original_drop=[r for r in times if r["step"]==original_drop],
                  panels=dict(all=panel(rows), local_match=panel([r for r in rows if r["local_match"]]),
                              focus=panel([r for r in rows if r["focus"]])))
    report = json.dumps(result, default=scalar, allow_nan=False, indent=2)
    HERE.mkdir(exist_ok=True)
    for k,v in (("alignment",matches),("branches",rows),("timeline",times)):
        write_csv(HERE/(k+".csv"),v)
    (HERE/"summary.json").write_text(report+"\n")
    require(all(sha(OUT/k)==v for k,v in frozen.items()), "previous audit changed")
    print("Restoration max",max(err.values()),"rows",len(matches),len(rows),len(times))
    print("32286599", json.dumps(primary,default=scalar))
    for r in details:
        print(r["branch"], "any15,tail15,tailSteps",r["any15"],r["tail15"],r["tail15_pass_steps"],
              "first J3target, J3near, J4near, hand, cmd",r["first_target_j3_beyond"],r["first_j3_near"],
              r["first_j4_near"],r["first_hand_drop"],r["first_command_drop"],
              "tail low/endZ/gap/driftG/driftTip/angleChange/flags",*[round(float(r[k] or 0),5) for k in
              ("tail_min_block_mm","end_block_mm","max_gap_mm","green_vs_issued_max_mm","tip_vs_issued_max_mm","right_cmd_max_change_deg","limited")])
    for name, p in result["panels"].items():
        print(name,p["issued"]["n"],"any15/tail15/hand_drop/j3_near",[(k,r["any15"],r["tail15"],r["hand_drop"],r["j3_near"]) for k,r in p.items()])
        print("joint lock gains vs issued/repeat and losses",*[p["both"][k] for k in ("gain_vs_issued","gain_vs_repeat","loss_vs_issued","loss_vs_repeat")])


if __name__=="__main__":
    main()
