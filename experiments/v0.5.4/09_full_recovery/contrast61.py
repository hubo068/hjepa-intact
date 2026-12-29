"""Descriptive, read-only contrasts for the frozen first-alert panel.

python -B contrast61.py runs/v054e_report/episodes.json runs/v054e_predictions.json
Append --markdown [--alerts-only] for the compact table and --intake PATH to
identify missing initial visual targets from the corresponding intake61 export.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys


ACTIONS = ("continue", "relift", "regrab", "view", "pose", "switch")
BRANCHES = (*ACTIONS, "oldguard")
SEEDS = (6101, 6102, 6103)
METHODS = ("continue", "regrab", "view",
           *(f"{g}_{s}" for g in ("obs", "intact") for s in SEEDS))
COLORS = "红黄绿"
LABELS = dict(empty="空", slip="滑", dip="探", held="持", unknown="疑")


def require(condition, *where):
    if not condition:
        raise ValueError(" ".join(map(str, where)))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def outcome(b, color):
    flags = tuple(p["passed"] for p in b["pieces"])
    require(len(flags) == 3 and all(type(x) is bool for x in (*flags, b["passed"], b["home"]))
            and sum(flags) == b["count"] and (all(flags) and b["home"]) == b["passed"],
            "Invalid endpoint", b.get("seed"), b.get("key"))
    if color is not None and "first_pass" in b:
        require(b["first_pass"] == flags[color], "Target outcome mismatch", b.get("seed"))
    return flags


def join(episodes, frozen, intake=None):
    """Validate the linkage before computing any contrasts. One record per layout."""
    decisions = frozen["decisions"]
    ids = {e["seed"] for e in episodes}
    require(len(ids) == len(episodes) == 100 and set(map(str,ids)) == set(decisions), "Layout set")
    if intake is not None:
        fresh = [v for v in intake["cases"] if v["split"] == "fresh"]
        prefix = {v["seed"]:v for v in fresh}
        require(prefix.keys() == ids and len(fresh) == len(ids), "Intake layout set")
    rows = []
    for e in sorted(episodes, key=lambda t:t["seed"]):
        s, event = e["seed"], e["event"]
        snap = decisions[str(s)]
        require(type(s) is int and e["split"] == "fresh" and e.get("injected") is None
                and bool(event) == bool(snap), "Expected matched fresh layout", s)
        color = event["c"] if event else None
        outcome(e["original"], color)
        missing = None
        if intake is not None:
            case = prefix[s]
            require(case["kind"] == ("risk" if event else "none") and not case["applied"]
                    and (not event or all(event[k] == case["event"][k] for k in ("q","c","truth","label"))),
                    "Intake mismatch", s)
            missing = [r["c"] for r in case["prefix"] if not r["target"]]
        if event:
            require(event["alarm"] and snap["seed"] == s and color in range(3)
                    and all(event[k] == snap[k] for k in ("q","c","label","ctrl_sha"))
                    and event["label"] in ("empty","slip","dip") and event["truth"] in LABELS,
                    "First alert mismatch", s)
            require(set(e["branch"]) == set(BRANCHES) and set(snap["selected"]) == set(METHODS),
                    "Incomplete panel", s)
            for key,b in e["branch"].items():
                outcome(b, color)
                require(b["seed"] == s and b["key"] == key and b["c"] == color and b["q"] == event["q"]
                        and 0 < b["cost"] <= 590-5*event["q"] and
                        (b["found"] is None if key in ACTIONS[:2] else type(b["found"]) is bool)
                        and (not b["switched"] or (key == "switch" and b["found"] and color == 2)),
                        "Branch mismatch", s, key)
            fixed = {"continue":0, "regrab":2, "view":1 if event["label"] == "dip" else 3}
            for name, value in snap["selected"].items():
                expected = fixed[name] if name in fixed else snap["predictions"][name]["action"]
                require(value in range(6) and value == expected, "Choice mismatch", s, name)
        else:
            require(snap is None and not e.get("branch"), "Unexpected branches", s)
        rows.append(dict(seed=s, event=event, original=e["original"], branches=e.get("branch",{}),
                         snap=snap, missing=missing))
    return rows


def pair(rows, left, right):
    """Positive differences favor the left policy. All counts use paired layouts."""
    diffs = {"episode":[], "target":[], "home":[], "count":[]}
    flags = []
    for r in rows:
        a,b = left(r),right(r)
        c = r["event"]["c"]
        pieces = [int(x["passed"])-int(y["passed"]) for x,y in zip(a["pieces"],b["pieces"])]
        if any(pieces):
            flags.append(r["seed"])
        for k,d in (("episode", int(a["passed"])-int(b["passed"])), ("target", pieces[c]),
                    ("home", int(a["home"])-int(b["home"])), ("count", a["count"]-b["count"])):
            diffs[k].append((r["seed"], d))
    result = dict(n=len(rows), any_piece_changed=flags)
    for key, items in diffs.items():
        wins = [s for s,d in items if d>0]
        losses = [s for s,d in items if d<0]
        result[key] = dict(wins=len(wins), losses=len(losses), ties=len(items)-len(wins)-len(losses),
                           win_ids=wins, loss_ids=losses, net=sum(d for s,d in items))
    return result


def utility(b):
    return b["passed"]+.2*b["first_pass"]+.1*b["count"]/3.-.1*b["cost"]/180.


def selected(row, method):
    return ACTIONS[row["snap"]["selected"][method]]


def policy(alerts, choose, shared_passed):
    keys = [choose(r) for r in alerts]
    arms = [r["branches"][key] for r,key in zip(alerts,keys)]
    passed = sum(b["passed"] for b in arms)
    return dict(n=len(arms), actions=dict(Counter(keys)), actual_switch=sum(b["switched"] for b in arms),
                fallback=sum(k == "switch" and b["found"] and not b["switched"] for k,b in zip(keys,arms)),
                switch_not_found=sum(k == "switch" and not b["found"] for k,b in zip(keys,arms)),
                not_found=sum(b["found"] is False for b in arms),
                first_aborted=sum(b["c"] in b["aborted"] for b in arms),
                target_passed=sum(b["first_pass"] for b in arms), passed=passed,
                passed_including_shared=passed+shared_passed,
                mean_count=mean(b["count"] for b in arms) if arms else None,
                mean_steps=mean(b["cost"] for b in arms) if arms else None,
                mean_utility=mean(map(utility,arms)) if arms else None)


def analyze(rows):
    alerts = [r for r in rows if r["event"]]
    shared = [r for r in rows if not r["event"]]
    shared_passed = sum(r["original"]["passed"] for r in shared)
    def branch(key):
        return lambda r:r["branches"][key]
    def compare(part, a, b):
        return pair(part, branch(a), branch(b))
    def ids(part):
        return [r["seed"] for r in part]
    def best(r):
        return max(ACTIONS, key=lambda a:utility(r["branches"][a]))
    sw, pose = branch("switch"), branch("pose")
    actual = [r for r in alerts if sw(r)["switched"]]
    fallback = [r for r in alerts if sw(r)["found"] and not sw(r)["switched"]]
    absent = [r for r in alerts if not sw(r)["found"]]
    comparable = [r for r in fallback if pose(r)["found"]]
    switch = dict(actual_ids=ids(actual), fallback_ids=ids(fallback), not_found_ids=ids(absent),
                  same_arm_both_found=compare(comparable, "switch", "pose"),
                  same_arm_both_found_ids=ids(comparable),
                  both_not_found=compare([r for r in absent if not pose(r)["found"]], "switch", "pose"),
                  found_disagrees=ids([r for r in alerts if sw(r)["found"] != pose(r)["found"]]),
                  actual_vs_pose=compare(actual, "switch", "pose"),
                  all_unswitched_vs_pose=compare(fallback+absent, "switch", "pose"))
    winners = {str(r["seed"]):[a for a in ACTIONS if r["branches"][a]["passed"]] for r in alerts}
    no_pass = [int(s) for s,v in winners.items() if not v]
    no_target = ids([r for r in alerts if not any(r["branches"][a]["first_pass"] for a in ACTIONS)])
    any_pass = len(alerts)-len(no_pass)
    # Remove duplicate opportunities for the same-arm pose logic in a sensitivity check.
    extra = ids([r for r in alerts if winners[str(r["seed"])] == ["switch"] and not sw(r)["switched"]])
    hindsight = dict(passing_actions=winners, all_failed_ids=no_pass,
                     target_never_passed_ids=no_target, target_possible=len(alerts)-len(no_target),
                     passed=any_pass, passed_including_shared=any_pass+shared_passed,
                     switch_only_without_switch_ids=extra,
                     excluding_unswitched_switch_passed=any_pass-len(extra),
                     utility_best=policy(alerts,best,shared_passed))
    result = dict(layouts=len(rows), alerts=len(alerts), shared=len(shared), shared_passed=shared_passed,
                  shared_failed_ids=ids([r for r in shared if not r["original"]["passed"]]),
                  colors=dict(Counter(COLORS[r["event"]["c"]] for r in alerts)),
                  truth_to_alert=dict(Counter(r["event"]["truth"]+"/"+r["event"]["label"] for r in alerts)),
                  restored_minus_original=pair(alerts,branch("continue"),lambda r:r["original"]),
                  original_passed=sum(r["original"]["passed"] for r in rows),
                  switch_minus_pose=switch, hindsight=hindsight,
                  regrab_minus_oldguard=compare(alerts,"regrab","oldguard"),
                  candidates={k:policy(alerts,lambda r:k,shared_passed) for k in BRANCHES},
                  methods={m:policy(alerts,lambda r:selected(r,m),shared_passed) for m in METHODS},
                  intact_minus_obs={}, missing_targets=None)
    if rows[0]["missing"] is not None:
        result["missing_targets"] = dict(
            color_count=sum(len(r["missing"]) for r in rows),
            shared_layouts=ids([r for r in shared if r["missing"]]),
            by_layout={str(r["seed"]):[COLORS[c] for c in r["missing"]] for r in rows if r["missing"]})
    for seed in SEEDS:
        a,b = f"intact_{seed}",f"obs_{seed}"
        changes = [r for r in alerts if selected(r,a) != selected(r,b)]
        same_logic = [r for r in changes if {selected(r,a),selected(r,b)} == {"pose","switch"}
                      and not sw(r)["switched"]]
        z = pair(alerts, lambda r:r["branches"][selected(r,a)], lambda r:r["branches"][selected(r,b)])
        z.update(changed_ids=ids(changes), pose_unswitched_ids=ids(same_logic),
                 zero_changed_ids=ids([r for r in alerts if r["snap"]["selected"][a] != r["snap"]["zero"][a]]))
        result["intact_minus_obs"][str(seed)] = z
    return result


def markdown(rows, alerts_only=False):
    """Compact Markdown. A missing re-detection is distinct from declining an arm switch."""
    def mark(score, c):
        if score["passed"]:
            return "全"
        return "单" if c is not None and score["pieces"][c]["passed"] else "×"
    def cell(r,k):
        b = r["branches"][k]
        suffix = "失" if b["found"] is False else "换" if b["switched"] else "回" if k=="switch" else ""
        if b["c"] in b["aborted"]:
            suffix += "撤"
        return mark(b,b["c"])+str(b["cost"])+suffix
    lines = [
        "各格数字为首次决策的计划步数，含等待和撤回。首警步数为发出新指令前已执行的步数。",
        "全表示整局通过，单表示告警块放稳脱手但整局未过，× 表示告警块未过。无告警行只标整局，— 表示共用原轨迹。",
        "失表示重定位未找到目标，换表示实际换臂，回表示找到目标后仍用原臂，撤表示首动作让行退出。",
        "空、滑、探、持、疑依次表示抓空、滑落、下探、持有、未知。首警列先写在线判定，箭头后写不同的事后判定。旧让行只供对照。",
        ("缺表示首警前或无告警全程未建立视觉目标的颜色。" if rows[0]["missing"] is not None else
         "两份主记录没有初始目标检测明细。无告警可能包括缺检测，不能视为确认持有。"),
        "",
        "| 布局 | 首警与步数 | 原轨 | 继续 | 复抬 | 重抓 | 让开重抓 | 改抓姿 | 尝试换臂 | 旧让行 |",
        "|---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"]
    for r in rows:
        e = r["event"]
        if not e and alerts_only:
            continue
        label = "无"
        if e:
            label = COLORS[e["c"]]+LABELS[e["label"]]
            if e["truth"] != e["label"]:
                label += "→"+LABELS[e["truth"]]
            label += " "+str(e["q"]*5)
        if r["missing"]:
            label += " 缺"+"".join(COLORS[c] for c in r["missing"])
        values = [str(r["seed"]),label,mark(r["original"],e["c"] if e else None)]
        values.extend(cell(r,k) if e else "—" for k in BRANCHES)
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--intake", type=Path)
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--alerts-only", action="store_true")
    args = parser.parse_args()
    if args.alerts_only and not args.markdown:
        parser.error("--alerts-only requires --markdown")
    rows = join(read(args.episodes), read(args.predictions), read(args.intake) if args.intake else None)
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.markdown:
        print(markdown(rows, args.alerts_only))
    else:
        report = analyze(rows)
        paths = [args.episodes, args.predictions] + ([args.intake] if args.intake else [])
        report["sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
