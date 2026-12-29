"""Offline single-block audit. No data from this file enters Retry61.

python -B src/pilotreport61.py report.json 4 [--partial]
Only the named JSON is written. Pressing --partial omits unfinished batches.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from labels60 import final, read
from measure57 import xyz, _tcp, sustained
from study61 import ACTIONS
from study51 import digest


D, L = Path("runs"), Path("logs")
COL = ("red", "yellow", "green")
PAPER = ("pink", "yellow", "green")


def require(ok, *context):
    if not ok:
        raise ValueError(context)


def diagnose(s):
    if s["passed"]:
        return "pass"
    if not s["found"]:
        return "no_localization"
    if not s["held"]:
        return "no_sustained_pickup"
    if not s["carry"]:
        return "lost_transfer_evidence"
    if not s["released"]:
        return "not_released"
    if not s["inside"]:
        return "outside_or_moving"
    return "drift"


def evidence(r, frames, arm, block, paper, command, z0, action):
    """All indices below are relative to the fork, never to the initial reset."""
    c, q = r["c"], r["q"]
    end = min(170, 5*((60 if c == 0 else 118)-q))
    require([v["k"] for v in frames] == list(range(34)), "log length", r["seed"])
    require(all(v["meta"]["choice"] == action and v["meta"]["start"] == q
                and v["meta"]["c"] == c and v["meta"]["step"] == v["k"]
                for v in frames), "mismatched action", r["seed"])
    note, m = frames[4]["note"], frames[4]["meta"]
    target = note["target"]
    found = target is not None
    original = int(c != 1)
    a = original if action == 2 else m["arm"]
    switched = a != original
    require(a in (0,1) and (action == 2 or switched == m["switched"]), "arm", a)
    if action != 2:
        require(all(v["meta"]["arm"] == a and v["meta"]["switched"] == switched
                    for v in frames[4:]), "arm changed after selection", r["seed"])
    if found:
        require(target.get("arm", a) == a, "target arm")
    n, carry, back = note["windows"]
    cost = frames[-1]["meta"]["cost"]
    require(0 < cost <= end and cost == (20+n+carry+back if found else 50), "cost", cost, end)
    arm, block, paper = arm[:end], block[:end], paper[:end]
    hand = arm[:, 7*a:7*a+7]
    center = xyz(block, .020)
    tip = _tcp(hand)
    gap = np.linalg.norm(tip-center, axis=1)
    height = center[:,2]-z0
    follows = (gap < .04) & (height >= .020)
    pick = slice(20,20+n)
    transport = slice(20+n,20+n+carry)
    measured = np.linalg.norm(_tcp(arm[:,:7])-_tcp(arm[:,7:]), axis=1)*1000.
    issued = np.linalg.norm(_tcp(command[:end,:7])-_tcp(command[:end,7:]), axis=1)*1000.
    offset = block[-25:,:3]-paper[-25:,:3]
    inside = ((np.abs(offset) < [.08,.12,.04]).all() and
              (np.linalg.norm(block[-25:,7:10],axis=1) < .5).all())
    s = dict(**final(block,paper,hand), arm=a, switched=switched, found=found,
             selection=m.get("selection"), target=target, cost=cost, end=end,
             windows=[n,carry,back], held=bool(found and sustained(follows[pick],15)),
             carry=bool(found and sustained(follows[transport],15)), inside=bool(inside),
             max_height_mm=float(height[20:].max()*1000.),
             min_tcp_mm=float(measured.min()), closest_step=int(measured.argmin()+1),
             steps_under_105=int((measured<105.).sum()), min_cmd_mm=float(issued.min()),
             offset_xyz_mm=(offset[-1]*1000.).tolist(),
             center_at_view_mm=(center[19]*1000.).tolist(),
             camera_error_mm=None, aim_error_mm=None, close_gap_mm=None)
    if found:
        # The k=4 image follows exactly twenty controls. Compare with the
        # block center then, not the final landed block or its starting pose.
        p = center[19,:2]
        for field, key in (("camera_error_mm","camera"),("aim_error_mm","tip")):
            delta = np.asarray(target[key])[:2]-p
            s[field] = float(np.linalg.norm(delta)*1000.)
            s[key+"_delta_xy_mm"] = (delta*1000.).tolist()
        closed = np.flatnonzero(hand[pick,6]<3.2)
        if len(closed):
            j = int(closed[0]+20)
            s.update(close_step=j+1,close_gap_mm=float(gap[j]*1000.),
                     close_xy_mm=float(np.linalg.norm(tip[j,:2]-center[j,:2])*1000.),
                     close_tracking_mm=float(np.linalg.norm(_tcp(command[j:j+1,7*a:7*a+7])[0]-tip[j])*1000.))
    s["diagnosis"] = diagnose(s)
    return s


def inspect(d, cfg, action, source_z):
    key = ACTIONS[action]
    traces = defaultdict(list)
    with (d/(key+".jsonl")).open() as stream:
        for row in map(json.loads,stream):
            traces[row["i"]].append(row)
    rows = cfg["job"]["cases"]
    require(set(traces) == {i for i,r in enumerate(rows) if r}, d, key, "slots")
    with np.load(d/(key+"_roll.npz"),allow_pickle=False) as data:
        arm, objs, commands = data["arm"], data["objects"], data["commands"]
        require(not data["done"].any() and arm.shape == commands.shape == (170,10,14)
                and objs.shape[:2] == (170,10) and all(np.isfinite(x).all() for x in (arm,objs,commands)),
                d, key, "invalid rollout")
    out = {}
    for i,r in enumerate(rows):
        if not r:
            continue
        c = r["c"]
        b = cfg["objects"].index(COL[c]+"_brick")
        p = cfg["objects"].index(PAPER[c]+"_paper")
        z0 = xyz(source_z[i,b][None],.020)[0,2]
        out[i] = evidence(r,traces[i],arm[:,i],objs[:,i,b],objs[:,i,p],commands[:,i],z0,action)
    return out


def batch(entry, old):
    name, j = entry["name"], entry["job"]
    d, src = D/name, D/j["parent"]
    cfg = read(d/"config.json")
    parent = read(src/"config.json")
    require(j["op"] == "pilot" and cfg["job"] == j and cfg["objects"] == parent["objects"]
            and j["seeds"] == parent["job"]["seeds"], name, "config")
    require(all(digest(src/k) == v for k,v in j["hashes"].items()), name, "changed source")
    errors = read(d/"restored.json")
    require(set(errors) == {ACTIONS[a] for a in j["actions"]}, name, "restore actions")
    restore = max(max(v.values()) for v in errors.values())
    require(restore <= 1.e-4, name, "restore",restore)
    with np.load(src/"state.npz",allow_pickle=False) as state:
        source_z = state["objects"][19]
    with np.load(d/"fork.npz",allow_pickle=False) as fork:
        for i,r in enumerate(j["cases"]):
            if not r:
                continue
            require(i == r["slot"] and j["seeds"][i] == r["seed"], name, "slot")
            with np.load(src/f"fork_{r['q']}.npz",allow_pickle=False) as before:
                require(set(before.files) == set(fork.files), name, "fork keys")
                for field in fork.files:
                    np.testing.assert_array_equal(fork[field][i],before[field][i])
    branches = {ACTIONS[a]:inspect(d,cfg,a,source_z) for a in j["actions"]}
    # Reconstruct the historical regrab's diagnostics as well, if the full
    # archive is present. The locked heldout.json remains the reference.
    previous = D/f"v054d_gpu{entry['gpu']}_13_sort"
    if (previous/"regrab_roll.npz").exists():
        prev = read(previous/"config.json")
        require(prev["job"]["cases"] == j["cases"] and prev["objects"] == cfg["objects"],
                previous,"unmatched old cases")
        branches["regrab"] = inspect(previous,prev,2,source_z)
    for i,r in enumerate(j["cases"]):
        if not r:
            continue
        o = old[r["seed"]]
        require(all(o[k] == r[k] for k in ("c","q","truth","label")) and
                o["id"] == previous.name+"_"+str(i), name, "old identity", r["seed"])
        results = {key:value[i] for key,value in branches.items()}
        base = o["detail"][2]
        if "regrab" in results:
            require(all(results["regrab"][k] == base[k] for k in
                        ("stable","released","found","passed","end")) and
                    results["regrab"]["cost"] == o["cost"][2], "historical mismatch",r["seed"])
        else:
            results["regrab"] = dict(**base,cost=o["cost"][2],switched=False,arm=int(r["c"]!=1))
        yield dict(run=name,slot=i,seed=r["seed"],color=COL[r["c"]],c=r["c"],q=r["q"],
                   truth=r["truth"],label=r["label"],old_pass=bool(o["success"][2]),
                   old_results=o["success"],restore_max=restore,branches=results)


def aggregate(rows, actions):
    out = {}
    for key in actions:
        states = [r["branches"][key] for r in rows]
        result = dict(n=len(states))
        for name in ("passed","found","switched","held","carry","stable","released"):
            result[name] = sum(bool(v[name]) for v in states) if all(name in v for v in states) else None
        result["diagnosis"] = Counter(v.get("diagnosis","unavailable") for v in states)
        result["steps_mean"] = float(np.mean([v["cost"] for v in states])) if states else None
        gaps = [v["min_tcp_mm"] for v in states if "min_tcp_mm" in v]
        errors = [v["camera_error_mm"] for v in states if v.get("camera_error_mm") is not None]
        result.update(min_tcp_mm=min(gaps,default=None),camera_n=len(errors),
                      camera_median_mm=float(np.median(errors)) if errors else None)
        out[key] = result
    return dict(n=len(rows),actions=out,
                any_new_pass=sum(any(r["branches"][a]["passed"] for a in actions[1:]) for r in rows),
                any_pass=sum(any(v["passed"] for v in r["branches"].values()) for r in rows))


def report(k,partial=False):
    old = {r["seed"]:r for r in read(D/"v054d_report"/"heldout.json")["records"]}
    require(len(old) == 12 and sum(r["success"][2] for r in old.values()) == 4
            and not any(any(r["success"][:2]) for r in old.values()),"unexpected historical reference")
    which = read(L/f"v054e_pilot{k}.json")["jobs"]
    require(len(which) == 4 and {v["gpu"] for v in which} == set(range(4)), "four batches")
    ids = which[0]["job"]["actions"]
    require(ids and len(set(ids)) == len(ids) and set(ids) <= {3,4,5}, "pilot actions")
    records, pending = [], []
    for job in which:
        expected=11 if k==12 and job['gpu']==2 else k
        if k==99:
            expected=read(L/"v054e_after_fresh.json")[job["gpu"]]
            require(job['job'].get('landing'),"expected final isolated probes")
        require(job["job"]["actions"] == ids and job["k"] == expected, "job mismatch")
        flag = L/(job["name"]+".exit")
        if not flag.exists() or flag.read_text().strip() != "0":
            require(partial, "not complete", job["name"])
            pending.append(job["name"])
            continue
        records.extend(batch(job,old))
    require(len(records) == len({r["seed"] for r in records}), "duplicate layout")
    if not pending:
        require({r["seed"] for r in records} == set(old), "missing case")
    actions = ["regrab"]+[ACTIONS[a] for a in ids]
    panels = dict(all=records,failed8=[r for r in records if not r["old_pass"]],
                  regression4=[r for r in records if r["old_pass"]])
    aliases={12:["historical","grasp A","grasp B","grasp C"],9:["historical","early","narrow","narrow switch"],
             99:["historical","landing D","landing E","landing F"]}
    return dict(k=k,complete=not pending,pending=pending,actions=actions,
                variants=dict(zip(actions,aliases.get(k,actions))),
                summary={key:aggregate(rows,actions) for key,rows in panels.items()},
                protocol=dict(scope="Isolated single-block probes of old alerts, not fresh layouts or full episodes",
                    old="Historical regrab. Held/carry and distances unavailable if the old rollout is absent.",
                    arm="k=4 metadata. 0 left, 1 right. Found means accepted visual target.",
                    held="15 consecutive steps with center >=20 mm above pre-pick level and <40 mm from active TCP, per window",
                    score="labels60.final over the original deadline. Last 25 controls stable and released.",
                    camera="XY error at control 20 against physical center. Scoring only, not an input.",
                    units="Metres for raw target fields, degrees for pitch/yaw. Offsets and drift in mm. Steps are fork-relative, 30 Hz.",
                    diagnosis="First unmet criterion, not proof of the cause of failure."),
                cases=sorted(records,key=lambda v:(v["old_pass"],v["c"],v["seed"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target",type=Path)
    parser.add_argument("k",type=int)
    parser.add_argument("--partial",action="store_true")
    args = parser.parse_args()
    result = report(args.k,args.partial)
    body = json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    args.target.write_text(body,encoding="utf8")
