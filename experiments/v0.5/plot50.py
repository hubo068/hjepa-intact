"""V0.5 offline and simulator figures, produced solely from audited exports."""
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path("runs/v050_report")
FONT = "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc"
INK, MUTED, GRID = "#143249", "#476277", "#d5e1e6"
TEAL, BLUE, CLAY = "#00756a", "#365d9c", "#a33c2e"
PALE, SKY, ROSE = "#e5f4ef", "#e9f0fa", "#fbe8e4"
S = 2


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT, size*S)


class Chart:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.image = Image.new("RGB", (width*S, height*S), "#fcfefd")
        self.d = ImageDraw.Draw(self.image)

    def text(self, x, y, words, size=18, color=INK, anchor="lm", limit=None):
        words = str(words)
        if limit is not None:
            while self.d.textlength(words, font=font(size)) > S*limit and size > 12:
                size -= 1
        self.d.text((round(x*S), round(y*S)), words, font=font(size), fill=color, anchor=anchor)

    def line(self, x, y, u, v, color=GRID, thick=1):
        self.d.line((x*S,y*S,u*S,v*S), fill=color, width=thick*S)

    def rect(self, x, y, w, h, color, radius=0):
        self.d.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S), radius=radius*S, fill=color)

    def point(self, x, y, color, r=6):
        self.d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S), fill=color)

    def save(self, path):
        self.image.resize((self.width*3//2, self.height*3//2), Image.Resampling.LANCZOS).save(path)


LEVELS = (
    ("single", "当前观测"),
    ("motion", "+  机械臂运动历史"),
    ("history", "+  过去四帧的阶段"),
    ("task", "+  颜色、手臂与目标关系"),
    ("skill", "+  当前技能与夹爪要求"),
)


def scale(values):
    """A common, labelled point scale for both decoders; bars would require zero."""
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("invalid MAE")
    low, high = min(values), max(values)
    step = max((high-low)/5, .0001)
    unit = 10**math.floor(math.log10(step))
    step = next(v*unit for v in (1, 2, 2.5, 5, 10) if v*unit >= step)
    first = max(0, math.floor(low/step-.15))
    last = math.ceil(high/step+.15)
    return [i*step for i in range(first, last+1)]


def offline(stages, skill):
    if (stages["split_sha256"] != skill["split_sha256"]
            or stages["norm_sha256"] != skill["norm_sha256"]
            or stages["episodes"]["val"] != skill["coverage"]["val"]["episodes"]):
        raise ValueError("stage and skill reports must share data and normalization")
    modes = ("single", "two", "five")
    scores = [stages["results"][mode]["mean"] for mode in modes]
    nt, nw = stages["val_ticks"], skill["coverage"]["val"]["windows"]
    changes = stages["results"]["single"]["runs"][0]["transition_n"]
    if not all(run["transition_n"] == changes for key in modes for run in stages["results"][key]["runs"]):
        raise ValueError("inconsistent counts of stage transitions")
    chart = Chart(1280, 1000)
    t, r, l = chart.text, chart.rect, chart.line
    t(48,48,"V0.5   /   历史信息如何影响阶段判断和动作预测？",32)
    t(48,99,f'积木颜色匹配     训练 {stages["episodes"]["train"]} 条轨迹     验证 {stages["episodes"]["val"]} 条轨迹'
             f'     观测频率 {stages["hz"]} Hz',18,MUTED)
    l(48,133,1232,133)
    t(48,169,"01    阶段一致率",24)
    t(1232,169,f'弱标签来自 V0.4 阶段跟踪器，包含未知阶段。取 {len(stages["seeds"])} 个训练种子的均值。',17,MUTED,"rm")
    for i, mode in enumerate(modes):
        t(48,251+48*i,f'{stages["modes"][mode]} 帧观测',19)
    for x, metric, caption, n, fg, bg in (
            (202,"accuracy","全部验证帧",nt,TEAL,PALE),
            (752,"transition_acc","阶段切换帧",changes,BLUE,SKY)):
        t(x,212,f"{caption}    {n:,} 帧",17,fg)
        for i, row in enumerate(scores):
            y = 251+48*i
            value = row[metric]
            if not 0 <= value <= 1:
                raise ValueError("invalid agreement")
            r(x,y-8,390,16,bg,4)
            if value:
                r(x,y-8,390*value,16,fg,4)
            t(x+480,y,f"{value:.2%}",19,fg,"rm")
    diffs = [(scores[-1][m]-scores[0][m])*100 for m in ("accuracy","transition_acc")]
    t(48,400,f"从单帧扩展到五帧，整体一致率变化 {diffs[0]:+.2f} 个百分点，"
             f"切换帧一致率变化 {diffs[1]:+.2f} 个百分点。",19)
    l(48,436,1232,436)

    t(48,475,"02    五步动作预测",24)
    t(1232,475,f"每个窗口预测 5 步 × 14 维，共 {nw:,} 个验证窗口。归一化平均绝对误差（MAE）越小越好。",17,MUTED,"rm")
    pairs = [[skill["metrics"][level+"_"+m]["norm_mae"] for m in ("bc","intact")] for level,_ in LEVELS]
    ticks = scale([v for pair in pairs for v in pair])
    x0, x1 = 353, 813
    def axis(v):
        return x0+(x1-x0)*(v-ticks[0])/(ticks[-1]-ticks[0])
    for i in (1,3):
        r(40,544+57*i,1200,56,"#f0f5f7",4)
    t(48,523,"逐行增加输入条件",16,MUTED)
    for tick in ticks:
        x = axis(tick)
        l(x,546,x,822)
        t(x,523,f"{tick:.5f}".rstrip("0").rstrip("."),15,MUTED,"mm")
    for mid, label, color in ((935,"BC",BLUE),(1050,"INTACT",TEAL)):
        chart.point(mid-45,523,color,5)
        t(mid+28,523,label,17,color,"rm")
    t(1232,523,"INTACT − BC",16,MUTED,"rm")
    for i, ((_, name),(bc, intact)) in enumerate(zip(LEVELS, pairs)):
        y = 572+57*i
        t(48,y,name,18)
        a, b = axis(bc), axis(intact)
        l(a,y-5,b,y+5,"#9eb2c2",3)
        chart.point(a,y-5,BLUE)
        chart.point(b,y+5,TEAL)
        t(963,y,f"{bc:.5f}",19,BLUE,"rm")
        t(1078,y,f"{intact:.5f}",19,TEAL,"rm")
        t(1232,y,f"{intact-bc:+.5f}",18,INK,"rm")
    l(48,846,1232,846)
    best = [min(range(len(pairs)),key=lambda i:pairs[i][j]) for j in (0,1)]
    wins = sum(a>b for a,b in pairs)
    labels = ["仅用当前观测","加入运动历史","加入阶段历史","加入显式任务","加入当前技能"]
    t(48,886,f"BC 的最低误差为 {pairs[best[0]][0]:.5f}（{labels[best[0]]}），"
             f"INTACT 的最低误差为 {pairs[best[1]][1]:.5f}（{labels[best[1]]}）。",20,limit=1180)
    t(48,929,f"匹配输入条件后，{len(pairs)} 组中有 {wins} 组的 INTACT 误差低于 BC。两者共享冻结的视觉与状态编码器。",18,MUTED)
    t(48,966,"BC 直接预测动作，INTACT 通过冻结的动作模型解码。当前技能、颜色和使用哪条手臂由在线规则估计。",16,MUTED)
    return chart


# Order makes the last four rows a 2 x 2 test under the same skills and verifier.
METHODS = (
    ("geometry", "几何控制"), ("endpoint", "末点插值"),
    ("reset", "INTACT 每次重置"), ("history", "+  阶段与状态历史"),
    ("task", "+  显式任务条件"), ("skills", "+  原子技能"),
    ("verified", "+  独立完成验证"), ("rules", "几何控制、技能与验证"),
    ("noactor", "两处均不用 INTACT"), ("masked", "仅在轨迹中使用"),
    ("headonly", "仅在恢复头中使用"), ("full", "轨迹和恢复头均使用"),
)


def closed(report):
    seeds, rows = report["seeds"], report["rows"]
    lookup = {(row["variant"],row["seed"]):row for row in rows}
    if (len(set(seeds)) != 8 or len(rows)!=96
            or set(lookup)!={(m,s) for m,_ in METHODS for s in seeds}):
        raise ValueError("closed.png requires all 12 paired methods and all 8 layouts")
    chart = Chart(1360, 1070)
    t, r, l = chart.text, chart.rect, chart.line
    t(44,47,"V0.5   /   INTACT 在五步轨迹和恢复判断中分别起什么作用？",30)
    t(44,93,"官方 sort_blocks 仿真    每格为首次达标步数，越少越好。每个布局每种方法只运行一次，最多 600 步。",18,MUTED)
    columns = [316+98*j for j in range(5)] + [931+98*j for j in range(3)]
    t(44,152,"控制方法",20)
    for start,end,cap,color in ((316,891,"5 个新布局",TEAL),(931,1308,"3 项指定诊断",BLUE)):
        t(start,152,cap,19,color)
        l(start,178,end,178,color,2)
    for x,s in zip(columns,seeds):
        t(x+45,207,s,16,INK,"mm")
    for x in (850,1268):
        t(x,207,"完成",16,MUTED,"mm")
    totals={}
    for i,(m,label) in enumerate(METHODS):
        y=254+54*i+(49 if i>=8 else 0)
        if i==8:
            l(44,y-71,1308,y-71)
            t(44,y-48,"保持技能分解与独立验证相同，切换 INTACT 的两个使用位置",18,INK)
        t(44,y,f"{i+1:02}",15,MUTED)
        t(88,y,label,18,INK,limit=217)
        counts=[0,0]
        for j,(x,s) in enumerate(zip(columns,seeds)):
            data=lookup[m,s]
            if data["set"]!=("fresh" if j<5 else "probe"):
                raise ValueError("unexpected layout grouping")
            success=bool(data["success"])
            counts[int(j>=5)]+=int(success)
            steps=int(data["steps"])
            if not 0 < steps <= 600:
                raise ValueError("invalid step count")
            title=str(steps) if success else ("超时" if steps==600 else f"失败 {steps}")
            r(x,y-21,90,42,(PALE if j<5 else SKY) if success else ROSE,5)
            t(x+45,y,title,19,INK if success else CLAY,"mm",80)
        totals[m]=counts
        for x,n,d,fg in ((850,counts[0],5,TEAL),(1268,counts[1],3,BLUE)):
            t(x,y,f"{n}/{d}",20,fg,"mm")
    l(44,933,1308,933)
    base, full = totals["noactor"], totals["full"]
    t(44,969,f"第 09 组和第 12 组分别完成 {base[0]}/5、{full[0]}/5 个新布局，"
             f"并通过 {base[1]}/3、{full[1]}/3 项指定诊断。",20)
    t(44,1012,"布局 49270 与 599802 用于回归复测。布局 43 的红块首次放置点沿 X 轴偏移 −105 毫米，用于检验错放后的恢复。",17,MUTED)
    t(44,1045,"最后四组都使用学习恢复头。轨迹分支关闭时使用末点插值，恢复分支关闭时去掉 INTACT 预测特征。",17,MUTED)
    return chart


def main():
    def read(key):
        return json.loads((OUT/(key+".json")).read_text(encoding="utf-8"))
    offline(read("stages"),read("skillfit")).save(OUT/"offline.png")
    if (OUT/"ablation.json").is_file():
        closed(read("ablation")).save(OUT/"closed.png")


if __name__ == "__main__":
    main()
