"""Paired V0.5.5 screen, second supplement.

Each seed identifies one layout. Each layout has six policies and the same
four fitted training seeds. All rates and differences are fractions. Only
the eight bridge contrasts form the Holm family. The interval and test keep
all four training repeats together when a layout is resampled or flipped.

Local checkout: python -B -m experiments stats68.py rows.json reports/v0.5.5
A10 flat src: python -B src/stats68.py rows.json figure_directory
"""
from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
import sys

import numpy as np

from pairs65 import BOOTSTRAPS, RNG_SEED, _counts, _summary
from panel66 import ACCENT, Figure, INK, LIGHT

N_LAYOUTS = 40
TRAINING = (681, 682, 683, 684)
GROUPS = ("BC", "I00", "Fwd", "Inv", "Split", "Blind")
METRICS = ("bridge", "event", "passed", "native")
CONTRASTS = (
    ("Split", "BC"), ("I00", "BC"), ("Split", "I00"), ("Split", "Inv"),
    ("Split", "Fwd"), ("Split", "Blind"), ("Fwd", "I00"), ("Inv", "I00"),
)


def _panel(rows, planned):
    """Validate the full factorial panel, including all failures and ties."""
    cells = {}
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping) or r.get("group") not in GROUPS:
            raise ValueError(f"row {i}: unknown group")
        for field in ("seed", "training"):
            v = r.get(field)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
                raise ValueError(f"row {i}: invalid {field}")
        if r["training"] not in TRAINING:
            raise ValueError(f"row {i}: unplanned training seed")
        key = (int(r["seed"]), int(r["training"]), r["group"])
        if key in cells:
            raise ValueError(f"duplicate cell {key}")
        for m in METRICS:
            if not isinstance(r.get(m), (bool, np.bool_)):
                raise ValueError(f"row {i}: expected boolean {m}")
        cells[key] = [int(r[m]) for m in METRICS]
    seeds = sorted({s for s, t, g in cells})
    if len(seeds) != N_LAYOUTS:
        raise ValueError(f"expected {N_LAYOUTS} layouts, received {len(seeds)}")
    if planned is not None and sorted(planned) != seeds:
        raise ValueError("observed and planned layout seeds differ")
    keys = [(s, t) for s in seeds for t in TRAINING]
    raw = {}
    for g in GROUPS:
        try:
            a = [cells[s, t, g] for s, t in keys]
        except KeyError as e:
            raise ValueError(f"missing cell {e.args[0]}") from e
        raw[g] = np.asarray(a, dtype=np.int64).reshape(N_LAYOUTS, len(TRAINING), len(METRICS))
    return seeds, keys, raw


def _exact_p(layout_counts):
    """Two-sided randomization test of the layout mean under sign exchangeability.

    The statistic's common denominator is 40 * 4. Integer differences preserve
    the magnitude of each layout's 0 to 4 net wins. Accumulate the multiplicity
    of each reachable sum, counting equality in both tails and ignoring ties.
    """
    mass = Counter({0: 1})
    seen = 0
    for d in layout_counts:
        if not isinstance(d, (int, np.integer)):
            raise ValueError("integer net wins required")
        if d:
            seen += int(d)
            nxt = Counter()
            for s, n in mass.items():
                nxt[s+int(d)] += n
                nxt[s-int(d)] += n
            mass = nxt
    hits = sum(n for s, n in mass.items() if abs(s) >= abs(seen))
    return hits / sum(mass.values())


def _holm(tests):
    bound = 0.
    for j, result in enumerate(sorted(tests.values(), key=lambda t: t["p"])):
        bound = max(bound, min(1., (len(tests)-j)*result["p"]))
        result["holm"] = bound


def analyze68(rows, planned=None):
    """Summarize audit66 episode rows. Optionally verify the 40 planned IDs.

    Retains the pairs65 summary, vote and percentile-bootstrap conventions.
    Each by_training entry describes 40 layouts. Each by_layout entry gives
    bridge successes out of four for every group. These are descriptive.
    """
    seeds, keys, raw = _panel(rows, planned)
    n = len(TRAINING)
    boot = np.random.default_rng(RNG_SEED).integers(N_LAYOUTS, size=(BOOTSTRAPS, N_LAYOUTS))
    totals = {g: a.sum(axis=1) for g, a in raw.items()}
    counts = {g: dict(zip(METRICS, a.sum(axis=0).tolist())) for g, a in totals.items()}
    groups = {g: {m: v/len(keys) for m, v in scores.items()} for g, scores in counts.items()}
    tests = {}
    descriptive = {m: {} for m in METRICS[1:]}
    for g, ref in CONTRASTS:
        label = f"{g}-{ref}"
        net = totals[g]-totals[ref]
        diff = raw[g]-raw[ref]
        for i, m in enumerate(METRICS):
            result = _summary(net[:, i]/n, seeds, boot)
            result["votes"] = _counts(diff[:, :, i])
            if m == "bridge":
                tests[label] = dict(result, p=_exact_p(net[:, i]), method="exact")
            else:
                descriptive[m][label] = result
    _holm(tests)
    interaction = (raw["Split"]-raw["Fwd"]-raw["Inv"]+raw["I00"])[:, :, 0]
    by_training = {}
    for j, t in enumerate(TRAINING):
        scores = {g: dict(zip(METRICS, a[:, j, :].sum(axis=0).tolist())) for g, a in raw.items()}
        paired = {}
        for g, ref in CONTRASTS:
            delta = raw[g][:, j, 0]-raw[ref][:, j, 0]
            paired[f"{g}-{ref}"] = dict(delta=float(delta.mean()), **_counts(delta))
        by_training[str(t)] = dict(counts=scores, bridge=paired,
                                   interaction=float(interaction[:, j].mean()))
    by_layout = {str(s): {g: int(totals[g][i, 0]) for g in GROUPS}
                 for i, s in enumerate(seeds)}
    return dict(layouts=len(seeds), seeds=seeds, pairs=len(keys), keys=[list(k) for k in keys],
                training=list(TRAINING), groups=groups, counts=counts, tests=tests,
                descriptive=descriptive, primary="bridge", by_training=by_training,
                by_layout=by_layout, interaction=_summary(interaction.mean(1), seeds, boot),
                bootstrap=dict(seed=RNG_SEED, draws=BOOTSTRAPS, level=.95, unit="layout"))


def _pp(v):
    return f"{v*100:+.2f}" if v else "0.00"


def _effects(s, path):
    chart = Figure(1330, 822, "训练目标如何影响三色分拣成功率？",
                   "每行用前组减后组。点为交接连续整局的成功率差，横线为按 40 个布局重采样的 95% 区间。")
    tests = s["tests"]
    reach = max(abs(q) for test in tests.values() for q in [*test["ci"], test["delta"]])
    limit = max(10, int(np.ceil(reach*10))*10)

    def x(value):
        return 440+value*100/limit*208

    chart.text(36, 178, "比较组", 18, INK, 700)
    for center, label in [(440, "成功率差（百分点）"), (855, "配对差  [95% 区间]"),
                          (1110, "布局胜 / 负 / 平"), (1260, "校正后 p")]:
        chart.text(center, 178, label, 18, INK, 700, "middle")
    for i in range(0, 8, 2):
        chart.box(24, 205+58*i, 1282, 58, "#f4f8fa")
    for step in (-1, -.5, 0, .5, 1):
        xx = x(step*limit/100)
        chart.box(xx, 198, 2 if not step else 1, 470, "#7f91a3" if not step else "#dee7ed")
        chart.text(xx, 693, f"{step*limit:g}", 16, LIGHT, 400, "middle")
    for i, (g, ref) in enumerate(CONTRASTS):
        t = tests[f"{g}-{ref}"]
        y = 234+58*i
        lo, hi = t["ci"]
        diff = t["delta"]
        color = ACCENT if diff > 0 else "#a5412a" if diff < 0 else LIGHT
        chart.text(36, y+6, f"{g} − {ref}", 18, INK, 600)
        chart.box(x(lo), y-2, max(1, x(hi)-x(lo)), 4, color)
        for v in (lo, hi):
            chart.box(x(v)-1, y-8, 2, 16, color)
        chart.box(x(diff)-7, y-7, 14, 14, color, 7)
        chart.text(855, y+6, f"{_pp(diff)}  [{_pp(lo)}, {_pp(hi)}]", 17, INK, 500, "middle")
        record = f'{t["wins"]} / {t["losses"]} / {t["ties"]}'
        chart.text(1110, y+6, record, 17, INK, 500, "middle")
        p = "<0.001" if t["holm"] < .001 else f'{t["holm"]:.3f}'
        chart.text(1260, y+6, p, 17, INK, 500, "middle")
    chart.text(32, 729, "对同一布局的四个训练种子先求平均，按差值正负统计布局胜负。零差计平，保留在区间估计中。", 17, LIGHT)
    chart.text(32, 761, "检验采用双侧精确符号翻转。八项主要比较统一做 Holm 校正，图中的区间未校正。", 17, LIGHT)
    chart.text(32, 793, "Split 与 Blind 的差反映物体监督的作用。Split 与 Inv 的差包含前向预测及物体监督两项变化。", 17, LIGHT)
    chart.save(path)


def _layouts(s, path):
    chart = Figure(1270, 1160, "同一布局下，重复训练四次能成功几次？",
                   "每格是该组在一个布局上的三色连续交接整局成功数。两栏按布局编号顺序排列，每个布局只出现一次。")
    chart.box(32, 150, 1206, 150, "#eff5f8", 10)
    chart.text(52, 193, "成功数 / 160 局", 17, LIGHT, 600)
    chart.text(52, 230, "整局成功率", 17, LIGHT, 600)
    chart.text(52, 274, "种子 681 至 684 各自成功数 / 40 局", 16, LIGHT, 500)
    for j, g in enumerate(GROUPS):
        xx = 381+140*j
        chart.text(xx, 191, f'{g}   {s["counts"][g]["bridge"]}', 19, INK, 700, "middle")
        chart.text(xx, 232, f'{s["groups"][g]["bridge"]*100:.1f}%', 26, ACCENT, 700, "middle")
        runs = [s["by_training"][str(t)]["counts"][g]["bridge"] for t in TRAINING]
        chart.text(xx, 274, " · ".join(map(str, runs)), 15, INK, 500, "middle")
    chart.box(635, 326, 1, 723, "#c2ced9")
    palette = ("#f0f3f5", "#d3ede8", "#91d0c5", "#278479", "#06594f")
    for col in (0, 1):
        left = 32+625*col
        chart.text(left, 355, "布局编号", 17, INK, 700)
        for j, g in enumerate(GROUPS):
            chart.text(left+155+77*j, 355, g, 17, INK, 700, "middle")
        for i, seed in enumerate(s["seeds"][20*col:20*(col+1)]):
            y = 371+i*34
            chart.text(left, y+21, seed, 16)
            for j, g in enumerate(GROUPS):
                xx = left+155+77*j
                score = s["by_layout"][str(seed)][g]
                chart.box(xx-36, y, 72, 30, palette[score], 5)
                chart.text(xx, y+21, score, 17, "#fff" if score >= 3 else INK, 700, "middle")
    chart.box(32, 1070, 1206, 1, "#c2ced9")
    chart.text(32, 1104, "深色代表四次都成功。每组在相同的 40 个独立布局上运行 160 局，四次训练作为同一布局内的重复。", 17, LIGHT)
    chart.text(32, 1136, "I00 仅用动作监督。Fwd 加入前向与物体监督，Inv 加入逆动力学。Split 同时使用两者，Blind 去掉物体监督。", 17, LIGHT)
    chart.save(path)


def render68(summary, directory):
    """Write both figures. Call only with the result of analyze68()."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    _effects(summary, out/"V055_dynamics_pairs.svg")
    _layouts(summary, out/"V055_dynamics_layouts.svg")


if __name__ == "__main__":
    records = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    render68(analyze68(records), sys.argv[2])
