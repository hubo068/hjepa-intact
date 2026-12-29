"""Regenerate the paired-screen figures from verified, private audit66 outputs."""
import json
import sys
from html import escape
from pathlib import Path
from xml.etree import ElementTree

PRIMARY = ("BC", "I00", "I10", "I01", "I11", "Weak", "Split")
EXTRA = ("Affine", "Direct", "NoGoal")
INK, LIGHT, ACCENT = "#142f42", "#486078", "#036967"


class Figure:
    def __init__(self, width, height, title, desc):
        self.data = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                     f'viewBox="0 0 {width} {height}" role="img">',
                     f'<title>{escape(title)}</title><desc>{escape(desc)}</desc>',
                     '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;'
                     'font-variant-numeric:tabular-nums}</style>']
        self.box(0, 0, width, height, "#ffffff")
        self.text(32, 37, "V0.5.5    /    SORT_BLOCKS    /    A10", 16, ACCENT, 700)
        self.text(32, 85, title, 30, INK, 700)
        self.text(32, 122, desc, 18, LIGHT)

    def box(self, x, y, w, h, color, radius=0):
        self.data.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                         f'rx="{radius}" fill="{color}"/>')

    def text(self, x, y, label, size=17, color=INK, weight=400, anchor="start"):
        self.data.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                         f'fill="{color}" font-weight="{weight}">{escape(str(label))}</text>')

    def save(self, path):
        s = "\n".join(self.data + ["</svg>"]) + "\n"
        ElementTree.fromstring(s)
        path.write_text(s, encoding="utf-8", newline="\n")


def counts(data, rows):
    seeds = data["main"]["seeds"]
    cells = {}
    for r in rows:
        key = r["seed"], r["group"], r["training"]
        if key in cells or not isinstance(r["bridge"], bool):
            raise ValueError(key)
        cells[key] = r["bridge"]
    out = {}
    for name in PRIMARY + EXTRA:
        trained = (651,652,653) if name in PRIMARY else (651,)
        out[name] = [sum(cells.pop((s,name,t)) for t in trained) for s in seeds]
        assert sum(out[name]) == data["groups"][name]["totals"]["bridge"]
    assert len(seeds) == len(set(seeds)) == 20 and not cells
    return out


def grid(data, rows, path):
    scores = counts(data, rows)
    chart = Figure(1160, 1060, "同一布局上，哪些方法完成了三色连续交接？",
                   "每行一个新布局。左侧数字为三次训练中成功的次数。右侧仅运行种子 651，单独列出。")
    chart.text(32, 180, "布局编号", 18, INK, 700)
    chart.text(484, 158, "三个训练种子", 17, ACCENT, 700, "middle")
    chart.text(978, 158, "单种子诊断", 17, LIGHT, 700, "middle")
    chart.box(805, 146, 2, 827, "#c2ced9")
    for j, name in enumerate(PRIMARY + EXTRA):
        x = (209 + 90*j) if j < 7 else (869 + (j-7)*106)
        chart.text(x, 193, name, 18, INK, 700, "middle")
        for i, value in enumerate(scores[name]):
            y = 207 + 36*i
            if j == 0:
                chart.text(32, y+23, data["main"]["seeds"][i], 17)
            fill = ("#f1f4f6","#c4e7e2","#66baaa",ACCENT)[value] if j < 7 else (
                "#335479" if value else "#f1f4f6")
            color = "white" if value == 3 or (j >= 7 and value) else INK
            chart.box(x-41, y, 82, 32, fill, 5)
            chart.text(x, y+23, value, 17, color, 700, "middle")
        total = sum(scores[name])
        chart.text(x, 960, f"{total}/{60 if j<7 else 20}", 17, INK, 700, "middle")
    chart.text(32, 960, "合计", 18, INK, 700)
    chart.box(32, 981, 1088, 1, "#d8e3eb")
    chart.text(32, 1011, "成功要求三块均完成交接、放稳脱手和双腕撤回。每组使用相同的落稳前缀与 590 步预算。", 17, LIGHT)
    chart.text(32, 1038, "深色表示该组所有训练种子均成功。相同布局上的重复训练不增加独立布局数。", 17, LIGHT)
    chart.save(path)


def effects(data, path):
    tests = data["main"]["tests"]
    assert len(tests) == 8
    chart = Figure(1190, 780, "改变训练目标，整局成功率变了多少？",
                   "每行用前组减后组。点为交接连续整局的配对差，横线为按 20 个布局重采样的 95% 区间。")
    limit = max(10, int(max(abs(v)*100 for r in tests.values() for v in r["ci"])/10+1)*10)
    def x(value):
        return 472+value*100/limit*222
    chart.text(32, 178, "比较组", 18, INK, 700)
    chart.text(472, 178, "差值（百分点）", 18, INK, 700, "middle")
    chart.text(880, 178, "配对差  [95% 区间]", 18, INK, 700, "middle")
    chart.text(1100, 178, "校正后 p", 18, INK, 700, "middle")
    for i in range(8):
        if i%2 == 0:
            chart.box(24, 205+58*i, 1136, 58, "#f5f8fa")
    for sign in (-1,-.5,0,.5,1):
        xx = x(sign*limit/100)
        chart.box(xx, 198, 2 if not sign else 1, 470, "#7f91a3" if not sign else "#dee7ed")
        chart.text(xx, 694, f"{limit*sign:g}", 16, LIGHT, 400, "middle")
    for i, (name, test) in enumerate(tests.items()):
        y = 234+58*i
        l,r = test["ci"]
        middle = 0. if abs(test["delta"]) < 1.e-10 else test["delta"]
        color = "#116a62" if middle >= 0 else "#a5412a"
        chart.text(32, y+6, name.replace("-", " − "), 18, INK, 600)
        chart.box(x(l), y-2, max(1,x(r)-x(l)), 4, color)
        for value in (l,r):
            chart.box(x(value)-1, y-8, 2, 16, color)
        chart.box(x(middle)-7, y-7, 14, 14, color, 7)
        label = f"{middle*100:+.1f}  [{l*100:+.1f}, {r*100:+.1f}]"
        chart.text(880, y+6, label, 17, INK, 500, "middle")
        chart.text(1100, y+6, f'{test["holm"]:.3f}', 17, INK, 500, "middle")
    chart.text(32, 734, "每个布局先平均三个训练种子的成败，再做双侧精确符号翻转检验。八个主要比较统一做 Holm 校正。", 17, LIGHT)
    chart.text(32, 761, "区间未经多重校正。结果只适用于这一批工程筛查布局，未检出差异也不能证明两组等效。", 17, LIGHT)
    chart.save(path)


def main(folder, out):
    summary, rows = (json.loads((folder/name).read_text(encoding="utf-8"))
                     for name in ("summary.json", "rows.json"))
    grid(summary, rows, out/"V055_closed_loop_pairs.svg")
    effects(summary, out/"V055_closed_loop_results.svg")


if __name__=="__main__":
    main(*(Path(p) for p in sys.argv[1:]))
