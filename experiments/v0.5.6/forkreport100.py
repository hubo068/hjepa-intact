"""Paired prefix/suffix contrasts. Reads only the two reviewed numerical receipts."""
from math import isfinite

from cross99 import DEV_ROOTS, _score


RUN = "v056_fork100"
PRIOR = "v056_dev98"
MODELS = ("Full", "C101")
CUTS = ((21, 3072), (32, 3072), (60, 3072), (60, 3073))
NAMES = {21: "红", 32: "黄", 60: "绿"}
LABELS = {21: "red", 32: "yellow", 60: "green"}
METRICS = ("placed", "slip", "target", "yellow", "green", "event")
COLUMNS = ("红放稳", "红滑落", "黄定位", "黄抓起", "绿抓起", "整局")
PHYSICAL = {"wrist_m", "wrist_euler", "jaw", "wrist_mps", "jaw_rate", "object_m",
            "object_quat", "object_mps", "object_dquat", "joints", "joint_rate",
            "joint_target", "links"}
INPUTS = {"robot", "prev", "ids", "skills", "goals", "views"}
ALL = PHYSICAL | INPUTS | {"commands", "request", "native", "raw", "affine"}


def _check(valid, reason):
    if not valid:
        raise ValueError(reason)


def _table(head, rows):
    def fmt(values):
        _check(len(values) == len(head), "table width")
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([fmt(head), fmt(["---"]*len(head)), *map(fmt, rows)])


def _continuous(name, seed):
    return f"{PRIOR if seed == 3072 else RUN}_{name}_{seed}_0"


def _cross(prefix, suffix, q, seed):
    return f"{RUN}_{prefix}to{suffix}q{q}_{seed}_0"


def _read(rows, name, seed):
    _check([r["seed"] for r in rows] == DEV_ROOTS, "layout order")
    grid = {}
    for r in rows:
        _check((r["group"], r["training"]) == (name, seed), "assignment")
        _check(r["task_edits"] == 0 and r["total"] == 7980, "actual authority")
        p = r["pieces"]
        red, yellow, green = (p[k] for k in ("red", "yellow", "green"))
        _check(r["targets"] == [red["target"], yellow["target"], green["target"]],
               "target flags")
        event, _ = _score(r)
        _check(red["slip"] is (red["first_slip"] is not None), "slip flag")
        values = (red["passed"], red["slip"], yellow["target"], yellow["pickup"],
                  green["pickup"], r["event"])
        _check(all(type(x) is bool for x in values) and event == values[-1], "physical flags")
        grid[r["seed"]] = dict(zip(METRICS, map(int, values)))
    return grid


def _matched(report, prefix, suffix, q, seed):
    job = _cross(prefix, suffix, q, seed)
    _check((report["job"], report["control"], report["switch_q"], report["color"],
            report["prefix"], report["suffix"], report["training"], report["n"])
           == (job, _continuous(prefix, seed), q, LABELS[q], prefix, suffix, seed, 10),
           "mislabeled prefix replay")
    rows = report["rows"]
    _check([r["seed"] for r in rows] == DEV_ROOTS, "control layout order")
    for r in rows:
        end, peak = r["end"], r["peak"]
        _check(set(end) == set(peak) == ALL, "missing physical or sensory channel")
        _check(all(0 <= end[k] <= peak[k] and isfinite(peak[k]) for k in ALL), "prefix error")
        _check(r["state_exact"] is (not any(end[k] for k in PHYSICAL)), "state equality")
        _check(r["input_exact"] is (not any(end[k] for k in INPUTS)), "input equality")
        _check(r["exact"] is (not any(peak.values())), "prefix equality")
        first = r["first_step"]
        _check((first is None) if r["exact"] else
               (type(first) is int and 1 <= first <= 5*q), "first divergent step")
    for k in ("input_exact", "state_exact", "exact"):
        _check(sum(r[k] for r in rows) == report[k], k+" total")
    return [r["seed"] for r in rows if r["exact"]]


def _effect(treatment, baseline, roots):
    result = dict(n=len(roots))
    for k in METRICS:
        differences = [treatment[i][k]-baseline[i][k] for i in roots]
        result[k] = dict(net=sum(differences), gained=differences.count(1),
                         lost=differences.count(-1))
    return result


def _effect_row(rows, effects, q, seed, fixed, mixed, treatment, baseline, matched):
    all_pairs = _effect(treatment, baseline, DEV_ROOTS)
    paired = _effect(treatment, baseline, matched)
    effects.append(dict(switch_q=q, seed=seed, fixed=fixed, mixed=mixed,
                        all=all_pairs, strict=paired, roots=matched))

    def cell(k):
        full = f'{all_pairs[k]["net"]:+d}'
        strict = f'{paired[k]["net"]:+d}' if matched else "—"
        return f"{full} / {strict}".replace("+0", "0")
    rows.append([NAMES[q], seed, fixed, len(matched), *map(cell, METRICS)])


def _describe(effects, q, seed, metric):
    # Compare both fixed backgrounds. Never pool old/new controls as fresh roots.
    entries = [e for e in effects if (e["switch_q"], e["seed"]) == (q, seed)]
    _check([e["fixed"] for e in entries] == list(MODELS), "contrasts out of order")
    def value(e):
        part = e["strict"]
        if not part["n"]:
            return "无严格配对"
        return f'{part[metric]["net"]:+d}/{part["n"]}'.replace("+0", "0")
    return "、".join(map(value, entries))


def summarize(current, prior):
    """Eight mixed runs, two new controls, two accepted controls from v056_dev98."""
    expected = {_cross(p, s, q, t) for q, t in CUTS for p, s in (MODELS, MODELS[::-1])}
    _check(set(current["forks"]) == expected, "branch inventory")
    records = {b["job"]: b["rows"] for b in current["records"]}
    _check(len(current["records"]) == 10 and
           set(records) == expected | {_continuous(g, 3073) for g in MODELS},
           "new records incomplete or repeated")
    for g in MODELS:
        c = _continuous(g, 3072)
        old = [b for b in prior["records"] if b["job"] == c]
        _check(len(old) == 1, "missing accepted control or duplicate")
        records[c] = old[0]["rows"]

    grid, matched = {}, {}
    agreement, outcomes, suffix_rows, prefix_rows = [], [], [], []
    effects = dict(suffix=[], prefix=[])

    def record(job, name, seed, timing, route):
        cells = grid[job] = _read(records[job], name, seed)
        outcomes.append([timing, seed, route,
                         *[sum(cell[k] for cell in cells.values()) for k in METRICS]])

    for seed in (3072, 3073):
        for g in MODELS:
            record(_continuous(g, seed), g, seed, "旧连续" if seed == 3072 else "新连续", g)
    for q, seed in CUTS:
        for p, s in (MODELS, MODELS[::-1]):
            job = _cross(p, s, q, seed)
            info = current["forks"][job]
            exact = matched[job] = _matched(info, p, s, q, seed)
            route = f"{p}→{s}"
            record(job, f"{p}to{s}q{q}", seed, NAMES[q], route)
            before = grid[_continuous(p, seed)]
            for i in exact:
                # Yellow assignment was already read at the q=32 boundary.
                if q >= 32:
                    _check(grid[job][i]["target"] == before[i]["target"], "changed fixed target")
                if q >= 60:
                    for k in ("yellow", "slip"):
                        _check(grid[job][i][k] == before[i][k], "changed pre-cut physical event")
            first = [r["first_step"] for r in info["rows"] if r["first_step"] is not None]
            def maximum(channel):
                value = 1000*max(r["end"][channel] for r in info["rows"])
                return f"{value:.3g}"
            agreement.append([NAMES[q], seed, route, info["state_exact"], info["input_exact"],
                              len(exact), min(first, default="—"), maximum("wrist_m"),
                              maximum("object_m"), maximum("object_mps")])

        def run(p, s):
            return _continuous(p, seed) if p == s else _cross(p, s, q, seed)
        for g in MODELS:
            h = "C101" if g == "Full" else "Full"
            mixed = run(g, h)
            _effect_row(suffix_rows, effects["suffix"], q, seed, g, mixed,
                        grid[run(g, "C101")], grid[run(g, "Full")], matched[mixed])
            mixed = run(h, g)
            _effect_row(prefix_rows, effects["prefix"], q, seed, g, mixed,
                        grid[run("C101", g)], grid[run("Full", g)], matched[mixed])

    tables = [
        _table(["切点", "种子", "前→后", "状态同", "输入同", "严格同", "首差步",
                "腕差", "物差", "速度差"], agreement),
        _table(["切点", "种子", "策略", *COLUMNS], outcomes),
        _table(["切点", "种子", "前段固定", "严格数", *COLUMNS], suffix_rows),
        _table(["切点", "种子", "后段固定", "严格数", *COLUMNS], prefix_rows)]
    captions = [
        "每行 10 个开发根布局。红、黄、绿分别表示保留前 105、160、300 步，从下一步切换两臂控制器。"
        "状态同、输入同分别核对切点处的已记录物理量与策略输入。严格同要求整个可观测前缀、指令和切点输入完全一致。"
        "首差步是该批最早出现差异的全局步。末三列为切点腕位、物体位置和物体线速的最大分量差，单位为毫米、毫米、毫米/秒。"
        "相机核对三视角特征，腕和关节速率由差分估计，未核对求解器内部状态。",
        "每行 10 局，各项为出现次数。旧连续两行复用上一轮已验收的 20 局，其余为新增 100 局。"
        "红滑落越少越好，其他列越多越好。黄定位表示派工时获得了有效目标，不代表定位准确。红放稳是终态，整局还要求三色搬运证据及双腕回家。",
        "固定前段，后段从 Full 换成 C101。每格为 C101 减 Full 的净局数，斜线左侧用全部 10 对，右侧仅用该行严格重演的配对，分母见严格数。"
        "无严格配对记为横线。黄色派工输入在切换动作头前已生成，因此黄切点换后段不能改变同起点的黄定位。",
        "固定后段，前段从 Full 换成 C101。净局数和分母同上。严格仅指交叉组与它自己前段的连续对照一致。"
        "被比较的两个前段本来就允许到达不同状态，差异同时包含物理状态、视觉记忆与动作历史的变化。"]
    exact_count = sum(len(keys) for keys in matched.values())
    def effect(which, q, seed, k):
        return _describe(effects[which], q, seed, k)
    summary = (
        f"80 个交叉重演中有 {exact_count} 个满足严格匹配。以下按固定 Full、固定 C101 的顺序给出严格子集的净增局数/配对数。"
        f"绿色切点换后段，绿块抓起在种子 3072 为 {effect('suffix',60,3072,'green')}，"
        f"3073 为 {effect('suffix',60,3073,'green')}。同切点换前段分别为 {effect('prefix',60,3072,'green')} 和 "
        f"{effect('prefix',60,3073,'green')}。黄色切点换前段，黄定位变化为 {effect('prefix',32,3072,'target')}。"
        f"红色切点换后段，红滑落变化为 {effect('suffix',21,3072,'slip')}。"
        "这些对照反复使用相同 10 个布局，属于故障定位，不能累计作独立样本。")
    return dict(tables=tables, captions=captions, summary=summary,
                matched=matched, effects=effects, exact=exact_count)
