"""Generate the static report figure from the paired physical run summaries."""
import argparse
from html import escape
import json
from pathlib import Path

LABELS = dict(A="A 原设置", xyz="仅位置", rot="仅旋转", fifth="仅第五步位姿", pose="全部位姿")
COLORS = dict(red="红", yellow="黄", green="绿")
FLAGS = dict(x="横向超限", y="纵向超限", z="高度超限", drift="漂移", speed="速度超限", release="未脱手")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def panel(root):
    study = read(root/"v055b_comparison.json")
    detail = read(root/"v055_motion.json")
    groups = {key: read(root/(study[key]["tag"]+"_report")/"episodes.json") for key in LABELS}
    seeds = [r["seed"] for r in groups["A"]]
    assert len(set(seeds)) == len(seeds) == 20
    for k, rows in groups.items():
        assert [r["seed"] for r in rows] == [r["seed"] for r in detail[k]["rows"]] == seeds
        changes = [s for s, a, b in zip(seeds, groups["A"], rows) if a["passed"] != b["passed"]]
        assert changes == study[k]["pairs"]["passed"]["changed"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="898" viewBox="0 0 1024 898" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">五种右手拾取控制方式的逐局对照</title>',
           '<desc id="desc">每行一个布局。按三块放稳、脱手和撤臂判断。未过格子标明失败颜色。</desc>',
           '<rect width="1024" height="898" fill="#f7f8fa" rx="10"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#162a40">']
    def label(x,y,s,size=16,anchor="middle",weight=400,color="#162a40"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{weight}" fill="{color}">{escape(str(s))}</text>')
    label(28,40,"把右腕控制权交还给旧 Actor 后，哪些布局改变了结果？",24,"start",700)
    label(28,72,"20 个工程布局  ·  同一起点  ·  红绿右手、黄块左手  ·  无重试  ·  每个格子一局",16,"start")
    label(98,118,"布局编号",17,"middle",700)
    for i,s in enumerate(seeds):
        label(98,164+34*i,s,16)
    for j,(k,rows) in enumerate(groups.items()):
        x = 177+165*j
        label(x+79,110,LABELS[k],17,"middle",700)
        label(x+79,132,str(sum(r["passed"] for r in rows))+"/20",15,"middle",600,"#425671")
        for i,r in enumerate(rows):
            y = 143+34*i
            detail_row = detail[k]["rows"][i]
            failures, hints = [], []
            for c,name in COLORS.items():
                flags = detail_row["pieces"][c]["failure"]
                assert bool(flags) != r["pieces"][c]["passed"]
                if flags:
                    failures.append(name)
                    hints.append(name+"块"+"、".join(FLAGS[f] for f in flags))
            if not r["home"]:
                failures.append("撤臂")
                hints.append("撤臂未通过")
            assert r["passed"] == (not failures)
            same = groups["A"][i]["passed"] == r["passed"]
            bg, fg = ("#dcefe7","#175947") if r["passed"] else ("#fae3da","#90371d")
            if not same:
                bg, fg = ("#137363","#ffffff") if r["passed"] else ("#ae4326","#ffffff")
            tooltip = "，".join([str(seeds[i]), LABELS[k], *hints] if hints else
                               [str(seeds[i]), LABELS[k], "通过"])
            svg.append(f'<g><title>{escape(tooltip)}</title><rect x="{x}" y="{y}" '
                       f'width="158" height="29" rx="4" fill="{bg}"/>')
            sign = "" if same else ("＋ " if r["passed"] else "− ")
            label(x+79,y+20,sign+("、".join(failures) or "通过"),15,"middle",600,fg)
            svg.append("</g>")
    label(28,848,"＋ 深绿表示相对 A 新增通过，− 深橙表示新增失败。浅色表示整局结果与 A 相同。",16,"start")
    label(28,875,"格中文字列出未通过的积木颜色或撤臂条件。五组均保留原夹爪控制、公共避让及安全限制。",15,
          "start",400,"#425671")
    return "\n".join(svg+["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(panel(args.root))
