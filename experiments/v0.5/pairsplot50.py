"""Render the frozen 100-layout V0.5 factorial comparison from two audit files."""
import csv
import json
import math

from plot50 import Chart, OUT, INK, MUTED, GRID, TEAL, CLAY, BLUE


METHODS = (
    ("noactor", "两处均关闭"),
    ("masked", "仅用于五步轨迹"),
    ("headonly", "仅用于恢复判断"),
    ("full", "轨迹和恢复均使用"),
)
EFFECTS = (
    ("action", "轨迹主效应", "两种恢复设置下，开启轨迹分支的平均变化"),
    ("recovery", "恢复主效应", "两种轨迹设置下，开启恢复分支的平均变化"),
    ("interaction", "交互效应", "开启恢复分支后，轨迹分支的效果变化"),
    ("joint", "共同开启的差异", "两处均使用与两处均关闭之差"),
)
# Index is 2 * baseline_success + candidate_success.
COLORS = ("#dce3e8", TEAL, CLAY, "#809cbc")


def prepare(rows, report):
    result = {k:{} for k,_ in METHODS}
    for row in rows:
        key, seed = row["method"], int(row["seed"])
        if key not in result or seed in result[key] or str(row["success"]) not in ("0","1"):
            raise ValueError("unrecognized, duplicate or invalid trial")
        if not 1 <= int(row["steps"]) <= 600:
            raise ValueError("unexpected episode length")
        result[key][seed] = int(row["success"])
    seeds = list(result["noactor"])
    if len(seeds)!=100 or any(set(col)!=set(seeds) for col in result.values()):
        raise ValueError("each condition must contain the same 100 layouts")
    # Keep the reference's original layout order, never sort by outcome.
    matrix = {m:[2*result["noactor"][s]+result[m][s] for s in seeds] for m in result}
    totals = {m:sum(col.values()) * 100 / len(seeds) for m,col in result.items()}
    off, a, b, both = (totals[m] for m,_ in METHODS)
    # Reconcile reported effects with the CSV in percentage points.
    expected = dict(action=((a-off)+(both-b))/2, recovery=((b-off)+(both-a))/2,
                    interaction=both-b-a+off, joint=both-off)
    effects = {}
    for name,_,_ in EFFECTS:
        effect = report["effects"][name]
        pp = float(effect["pp"])
        low, high = map(float, effect["ci95"])
        if (not all(math.isfinite(v) for v in (pp,low,high)) or low>high
                or not math.isclose(pp,expected[name],abs_tol=1e-6)):
            raise ValueError(f"invalid or inconsistent effect: {name}")
        effects[name] = (pp, low, high)
    return matrix, effects


def pp_label(v):
    if abs(v)<1e-8:
        return "0.0"
    # Preserve the sign if interpolation puts a percentile just off zero.
    return (f"{v:+.3g}" if abs(v)<.05 else f"{v:+.1f}").replace("-","−")


def draw(matrix, effects, matched=False):
    chart = Chart(1440, 1100)
    t, r, l, dot = chart.text, chart.rect, chart.line, chart.point
    t(46,46,"V0.5   /   在五步轨迹和恢复判断中使用 INTACT，成功率有何变化？",32)
    subtitle=("补充分析     100 个第 20 步落稳位姿一致的布局，含原样本与补充样本。与主试验有重叠，不合并计数。"
              if matched else "主试验     官方 sort_blocks 仿真，预先固定 100 个布局 × 4 种设置，每个布局只计各组首回合，最多 600 步。")
    t(46,98,subtitle,19,MUTED)
    l(46,133,1394,133)

    t(46,170,"01    按布局配对比较",24)
    t(1394,170,"以两处均关闭为基准。每列对应同一布局，四行顺序一致。",18,MUTED,"rm")
    t(46,219,"INTACT 使用位置",17,MUTED)
    t(300,219,"成功率",17,MUTED,"rm")
    t(338,219,"每格代表一个布局",17,MUTED)
    # Denser spacing within each decade helps locate individual gains and losses.
    for x,idx,name in [(1045,1,"新增成功"),(1148,2,"转为失败"),(1251,3,"均成功"),(1350,0,"均失败")]:
        r(x-43,213,12,12,COLORS[idx],2)
        t(x+7,219,name,16,INK,"mm")
    for j,(method,title) in enumerate(METHODS):
        y=268+52*j
        line=matrix[method]
        if j in (0,3):
            r(36,y-24,1368,48,"#f1f5f7",5)
        t(46,y,title,19)
        t(300,y,f"{line.count(1)+line.count(3)}%",22,INK,"rm")
        for pos,v in enumerate(line):
            x=338+pos*6+(pos//10)*4
            r(x,y-13,5,26,COLORS[v],1)
        for x,idx in [(1045,1),(1148,2),(1251,3),(1350,0)]:
            value = "—" if j==0 and idx in (1,2) else str(line.count(idx))
            t(x,y,value,20,COLORS[idx] if j and idx in (1,2) else INK,"mm")
    t(46,479,"四组共用原子技能、独立完成验证和夹持保护。关闭轨迹分支时用末点插值，关闭恢复分支时恢复头只使用观测、历史与任务信息。",17,MUTED,limit=1340)
    l(46,519,1394,519)

    t(46,562,"02    成功率差异与不确定性",24)
    t(1394,562,"点表示估计值，横线表示 95% 置信区间。单位为百分点。",18,MUTED,"rm")
    t(46,614,"比较项",17,MUTED)
    t(1130,614,"估计值",17,MUTED,"rm")
    t(1322,614,"95% 置信区间",17,MUTED,"mm")
    # Keep a symmetric axis with breathing room even for near-zero differences.
    bound = max(abs(v) for triple in effects.values() for v in triple)
    spacing = next(x for x in (2, 2.5, 4, 5, 7.5, 10, 15, 20, 25, 35, 50, 75, 100) if 3*x>=bound*1.05)
    center, radius = 745, 261
    def project(v):
        return center + radius*v/(3*spacing)
    r(36,836,1368,56,"#eef4f9",5)
    for i in range(-3,4):
        tick = i*spacing
        x = project(tick)
        label = f"{tick:+g}".replace("-","−") if tick else "0"
        t(x,614,label,16,INK if i==0 else MUTED,"mm")
        l(x,638,x,892,MUTED if i==0 else GRID,2 if i==0 else 1)
    for j,(name,title,caption) in enumerate(EFFECTS):
        y=666+66*j
        pp,low,high=effects[name]
        color = TEAL if j==3 else BLUE
        t(46,y-11,title,19)
        t(46,y+15,caption,15,MUTED,limit=392)
        l(project(low),y,project(high),y,color,3)
        for endpoint in (low,high):
            l(project(endpoint),y-8,project(endpoint),y+8,color,2)
        dot(project(pp),y,"#fcfefd",9)
        dot(project(pp),y,color,6)
        t(1130,y,pp_label(pp),21,color,"rm")
        t(1322,y,f"[ {pp_label(low)},  {pp_label(high)} ]",19,INK,"mm",180)
    l(46,922,1394,922)
    both = matrix["full"]
    gains, losses = both.count(1), both.count(2)
    pp, low, high = effects["joint"]
    if not (gains or losses):
        conclusion = "两处均使用与两处均关闭时，100 个布局的成败完全一致。后续仍需在更多布局上验证。"
    else:
        conclusion = (f"两处均使用后，{gains} 个布局由失败转为成功，{losses} 个由成功转为失败。"
                      f"成功率变化 {pp_label(pp)} 个百分点。")
        if low<=1e-8 and high>=-1e-8:
            conclusion += "区间包含 0，净变化方向仍不确定。"
        else:
            conclusion += "该区间未覆盖 0，结论仅限本轮设置。"
    t(46,965,conclusion,20,INK,limit=1340)
    t(46,1014,"主效应在另一个分支开、关两种情况下等权平均。交互效应衡量两个分支一起使用时，效果偏离简单相加的程度。",17,MUTED,limit=1340)
    t(46,1055,"每次以布局为单位联合重采样四组结果，共 50,000 次，取 2.5% 和 97.5% 分位数。单项区间未校正多重比较。",17,MUTED,limit=1340)
    return chart


def main():
    with (OUT/"v050_paired100.csv").open(encoding="utf-8-sig",newline="") as handle:
        matrix, effects = prepare(csv.DictReader(handle),
                                  json.loads((OUT/"factorial.json").read_text(encoding="utf-8")))
    dest = OUT/"paired100.png"
    draw(matrix,effects).save(dest)
    print(dest, "full vs noactor", "gains",matrix["full"].count(1),
          "losses",matrix["full"].count(2), "effects",effects)


if __name__=="__main__":
    main()
