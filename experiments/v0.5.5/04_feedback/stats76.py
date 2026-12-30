"""V0.5.5 supplement III. Matched layouts, five training repeats per cell.

All effects and intervals are fractions. Trials do not become independent
when a new fitted seed acts on an old layout. Keep the five outcomes paired
within each root for bootstraps and the exact sign-randomization statistic.
Only the twelve prespecified bridge comparisons form the primary family.
The interactions and other metrics are descriptive. Switch uses the same
Split checkpoints for a separate, secondary comparison.
"""
from collections.abc import Mapping
import json
from pathlib import Path
import sys
import numpy as np

from pairs65 import BOOTSTRAPS, RNG_SEED, _counts, _summary
from panel66 import ACCENT, Figure, INK, LIGHT
from stats68 import _exact_p, _holm

N_LAYOUTS = 50
TRAINING = (721, 722, 723, 724, 725)
GROUPS = ("BC", "I00", "Latent", "Inv", "Blind", "Fwd", "Split")
METRICS = ("bridge", "event", "passed", "native")
CONTRASTS = (
    ("Split", "BC"), ("I00", "BC"), ("Split", "I00"),
    ("Latent", "I00"), ("Inv", "I00"), ("Blind", "Inv"),
    ("Blind", "Latent"), ("Fwd", "Latent"), ("Split", "Blind"),
    ("Split", "Fwd"), ("Split", "Inv"), ("Fwd", "I00"),
)
INTERACTIONS = {
    "Blind-Latent-Inv+I00": ("Blind", "Latent", "Inv", "I00"),
    "Split-Fwd-Inv+I00": ("Split", "Fwd", "Inv", "I00"),
}
PAIR_SIZE, SEED_SIZE = (1450, 972), (1310, 798)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0


def _panel(rows, planned, groups):
    if planned is None:
        from pilot72 import FRESH
        planned = FRESH
    planned = list(planned)
    if (len(planned) != N_LAYOUTS or not all(map(_integer, planned))
            or len(set(planned)) != N_LAYOUTS):
        raise ValueError("expected 50 unique preassigned layouts")
    seeds = sorted(map(int, planned))
    expected = set(seeds)
    cells = {}
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping) or row.get("group") not in groups:
            raise ValueError(f"unplanned policy in row {i}")
        if not _integer(row.get("seed")) or row["seed"] not in expected:
            raise ValueError(f"unplanned layout in row {i}")
        if not _integer(row.get("training")) or row["training"] not in TRAINING:
            raise ValueError(f"unplanned training seed in row {i}")
        key = int(row["seed"]), int(row["training"]), row["group"]
        if key in cells:
            raise ValueError(f"duplicate cell {key}")
        if not all(isinstance(row.get(m), (bool, np.bool_)) for m in METRICS):
            raise ValueError(f"missing or nonboolean score in row {i}")
        if (row["bridge"] or row["event"]) and not row["passed"]:
            raise ValueError(f"positive transfer with failed placement in row {i}")
        cells[key] = [int(row[m]) for m in METRICS]
    keys = [(s, t) for s in seeds for t in TRAINING]
    try:
        raw = {g: np.array([cells[s, t, g] for s, t in keys], dtype=np.int64).reshape(
            N_LAYOUTS, len(TRAINING), len(METRICS)) for g in groups}
    except KeyError as exc:
        raise ValueError(f"missing planned cell {exc.args[0]}") from exc
    return seeds, keys, raw


def _effect(matrix, seeds, boot):
    """Matrix is [layout, training], signed before averaging. Retain exact ties."""
    net = matrix.sum(1)
    s = _summary(net / len(TRAINING), seeds, boot)
    s["delta"] = float(matrix.sum()) / matrix.size
    s["votes"] = _counts(matrix)
    return s


def _compare(rows, planned, groups, contrasts, primary):
    seeds, keys, raw = _panel(rows, planned, groups)
    boot = np.random.default_rng(RNG_SEED).integers(N_LAYOUTS, size=(BOOTSTRAPS, N_LAYOUTS))
    totals = {g: dict(zip(METRICS, m.sum((0, 1)).tolist())) for g, m in raw.items()}
    rates = {g: {k: n/len(keys) for k, n in t.items()} for g, t in totals.items()}
    tests = {}
    descriptive = {m: {} for m in METRICS[1:]}
    for g, ref in contrasts:
        name = g+"-"+ref
        d = raw[g] - raw[ref]
        for i, m in enumerate(METRICS):
            s = _effect(d[:, :, i], seeds, boot)
            if m == "bridge":
                tests[name] = dict(s, p=_exact_p(d[:, :, i].sum(1)), method="exact")
            else:
                descriptive[m][name] = s
    if primary:
        _holm(tests)

    # First difference of differences tests latent forward x inverse with no
    # object supervision. The second combines latent forward and object losses
    # as one factor. Neither enters the primary family or gets a p value.
    int_matrix = {}
    if primary:
        for name, (full, fwd, inv, none) in INTERACTIONS.items():
            int_matrix[name] = (raw[full]-raw[fwd]-raw[inv]+raw[none])[:, :, 0]
    interactions = {k: _effect(v, seeds, boot) for k, v in int_matrix.items()}
    by_seed = {}
    for j, t in enumerate(TRAINING):
        counts = {g: dict(zip(METRICS, a[:, j, :].sum(0).tolist())) for g, a in raw.items()}
        paired = {}
        for g, ref in contrasts:
            diff = raw[g][:, j, 0] - raw[ref][:, j, 0]
            paired[g+"-"+ref] = dict(delta=float(diff.mean()), **_counts(diff))
        by_seed[str(t)] = dict(counts=counts, bridge=paired,
                               interactions={k: float(v[:, j].mean()) for k, v in int_matrix.items()})
    by_layout = {str(s): {g: int(v[i, :, 0].sum()) for g, v in raw.items()}
                 for i, s in enumerate(seeds)}
    return dict(layouts=len(seeds), seeds=seeds, pairs=len(keys), keys=[list(k) for k in keys],
                training=list(TRAINING), groups=rates, counts=totals, tests=tests,
                descriptive=descriptive, primary="bridge", by_training=by_seed,
                by_layout=by_layout, interactions=interactions,
                family="primary_holm_12" if primary else "secondary_switch_unadjusted",
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))


def analyze76(rows, planned=None):
    """Analyze exactly 1750 scored episodes from seven primary groups."""
    return _compare(rows, planned, GROUPS, CONTRASTS, True)


def switch76(split_rows, switch_rows, planned=None):
    """Secondary analysis of 250 matched repeats. Caller verifies checkpoint identity."""
    a, b = list(split_rows), list(switch_rows)
    if any(not isinstance(r, Mapping) or r.get("group") != "Split" for r in a):
        raise ValueError("expected Split rows")
    if any(not isinstance(r, Mapping) or r.get("group") != "Switch" for r in b):
        raise ValueError("expected Switch rows")
    return _compare(a+b, planned, ("Split", "Switch"), (("Switch", "Split"),), False)


def _point(x):
    return f"{x*100:+.2f}".replace("-", "−") if abs(x) >= .00005 else "0.00"


def _effects(s, path):
    chart = Figure(*PAIR_SIZE, "加入动力学监督后，整局成功率改变了多少？",
                   "主指标为三色交接整局。点是前组减后组的成功率差，线段是按 50 个根布局重采样的单项 95% 区间。")
    tests = s["tests"]
    reach = max(abs(v) for t in tests.values() for v in (*t["ci"], t["delta"]))
    limit = max(10, int(np.ceil(reach*10))*10)

    def x(v):
        return 428 + 196*v*100/limit

    chart.text(32, 176, "前组 − 后组", 18, INK, 700)
    for xx, title in ((428, "成功率差（百分点）"), (804, "差值与单项区间"),
                      (1036, "新增 / 损失"), (1214, "布局胜 / 负 / 平"), (1364, "Holm p")):
        chart.text(xx, 176, title, 18, INK, 700, "middle")
    for i in range(0, len(CONTRASTS), 2):
        chart.box(24, 198+51*i, 1402, 51, "#f2f7f9")
    for t in (-1, -.5, 0, .5, 1):
        xx = x(t*limit/100)
        chart.box(xx, 198, 2 if t == 0 else 1, 612, "#8295a3" if t == 0 else "#dbe4eb")
        chart.text(xx, 837, f"{t*limit:g}", 16, LIGHT, 400, "middle")
    for i, (g, ref) in enumerate(CONTRASTS):
        row = tests[g+"-"+ref]
        diff, (lo, hi) = row["delta"], row["ci"]
        y = 223 + 51*i
        color = ACCENT if diff > 0 else "#aa442e" if diff < 0 else LIGHT
        chart.text(32, y+6, g+" − "+ref, 18, INK, 600)
        chart.box(x(lo), y-2, max(1, x(hi)-x(lo)), 4, color)
        for endpoint in (lo, hi):
            chart.box(x(endpoint)-1, y-8, 2, 16, color)
        chart.box(x(diff)-7, y-7, 14, 14, color, 7)
        chart.text(804, y+6, f"{_point(diff)}   [{_point(lo)}, {_point(hi)}]", 17, INK, 500, "middle")
        votes = row["votes"]
        chart.text(1036, y+6, f'{votes["wins"]} / {votes["losses"]}', 17, INK, 500, "middle")
        chart.text(1214, y+6, f'{row["wins"]} / {row["losses"]} / {row["ties"]}', 17, INK, 500, "middle")
        p = "<0.0001" if row["holm"] < .0001 else f'{row["holm"]:.4f}'
        chart.text(1364, y+6, p, 17, INK, 600, "middle")
    chart.text(32, 877, "新增与损失在 250 对同布局、同训练种子的整局结果上计数。布局胜负取该布局五对结果的净差方向，零差为平。", 17, LIGHT)
    chart.text(32, 909, "按根布局进行双侧精确符号翻转检验。12 项主比较共用 Holm 校正，区间未经多重校正。两项交互及进度对照另报。", 17, LIGHT)
    chart.text(32, 941, "Latent 与 I00 的差反映仅加隐状态前向监督的变化。Split 与 Inv 的差同时包含隐状态前向监督和物体监督。", 17, LIGHT)
    chart.save(path)


def _seed_panel(s, path):
    chart = Figure(*SEED_SIZE, "同一批布局上，训练种子与判据如何影响结果？",
                   "每行一个训练组。左侧每个种子使用相同的 50 个布局，右侧按四项判据各统计 250 局的成功数。")
    chart.box(151, 151, 535, 40, "#e2f2ef", 6)
    chart.box(705, 151, 578, 40, "#eaf0f6", 6)
    chart.text(419, 178, "交接整局  ·  每个种子 50 局", 18, ACCENT, 700, "middle")
    chart.text(994, 178, "各判据通过数  ·  每组 250 局", 18, INK, 700, "middle")
    chart.text(32, 229, "训练组", 18, INK, 700)
    for j, t in enumerate(TRAINING):
        chart.text(208+105*j, 229, t, 18, INK, 600, "middle")
    headings = ("交接整局", "独立动作", "放稳撤回", "原生命中")
    for k, name in enumerate(headings):
        chart.text(778+144*k, 229, name, 17, INK, 700, "middle")
    shades = ("#edf5f4", "#d5ebe7", "#a4d8ce", "#68b8a9", "#268476", "#045c56")
    for i, g in enumerate(GROUPS):
        y = 271 + 56*i
        if i%2 == 0:
            chart.box(24, y-28, 1260, 56, "#f6f9fb")
        chart.text(32, y+6, g, 19, INK, 700)
        for j, t in enumerate(TRAINING):
            n = s["by_training"][str(t)]["counts"][g]["bridge"]
            mark = int(n/10)
            chart.box(160+105*j, y-22, 96, 44, shades[mark], 5)
            chart.text(208+105*j, y+7, n, 20, INK if mark < 4 else "#ffffff", 700, "middle")
        for k, metric in enumerate(METRICS):
            n = s["counts"][g][metric]
            xx = 778 + 144*k
            chart.text(xx, y+6, n, 20, ACCENT if k == 0 else INK, 700 if not k else 500, "middle")
    chart.box(695, 206, 1, 427, "#c7d8e1")
    chart.box(26, 653, 1258, 1, "#c7d8e1")
    chart.text(32, 686, "左表底色越深，通过局数越多。交接整局检查三块在规定的拾取和搬运交界处持续夹持，以及放稳、脱手和撤回。", 17, LIGHT)
    chart.text(32, 718, "独立动作由物理记录识别同一次连续抓放。放稳撤回看稳定末态与双腕返回。原生命中仅要求仿真原版成功条件曾满足。", 17, LIGHT)
    chart.text(32, 750, "I00 仅动作监督，Latent 加隐状态前向，Inv 加逆向，Blind 合用两者。Fwd 和 Split 分别在 Latent 和 Blind 上加物体监督。", 17, LIGHT)
    chart.text(32, 782, "五个种子在同一布局上的重复不增加独立布局数量。种子间差异仅作描述。", 17, LIGHT)
    chart.save(path)


def render76(summary, directory):
    """Create both main figures from analyze76 output, excluding secondary comparisons."""
    if (summary["family"] != "primary_holm_12" or summary["layouts"] != N_LAYOUTS
            or summary["training"] != list(TRAINING) or summary["pairs"] != N_LAYOUTS*len(TRAINING)
            or set(summary["tests"]) != {g+"-"+ref for g, ref in CONTRASTS}):
        raise ValueError("expected the complete primary panel")
    for g in GROUPS:
        for m in METRICS:
            total = sum(summary["by_training"][str(t)]["counts"][g][m] for t in TRAINING)
            if total != summary["counts"][g][m]:
                raise ValueError("seed and group counts differ")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    _effects(summary, out/"V055_feedback_pairs.svg")
    _seed_panel(summary, out/"V055_feedback_seeds.svg")


if __name__ == "__main__":
    # python -B -m experiments stats76.py rows.json reports/v0.5.5
    records = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    render76(analyze76(records), sys.argv[2])
