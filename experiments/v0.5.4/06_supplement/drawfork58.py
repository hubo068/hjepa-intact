"""Render the audited layout as a self-contained Chinese SVG. No simulation or model imports."""
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape


ROOT = Path("runs/v054s2_forkaudit")
SEED = "32286599"
BRANCHES = {"issued":"原指令", "repeat":"原指令重复", "still_left":"停左臂",
            "anchor":"锚定位置", "rotation":"锁定姿态", "both":"锚定位置＋锁定姿态"}
INK, MUTED, LINE = "#182F47", "#455F75", "#D8E2EC"
BLUE, ORANGE, GREEN, RED = "#235FB2", "#B14E0B", "#007960", "#AB3F55"
W, H = 1500, 1518


def samples(path):
    result = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["seed"] != SEED or not 371 <= int(row["step"]) <= 415:
                continue
            curve = result.setdefault(row["branch"], {})
            t = int(row["step"])
            assert t not in curve
            curve[t] = {k:float(v) for k,v in row.items()
                        if v and k in ("tip_mm","command_mm","block_mm","gap_mm","j3","j4","j3_target","j4_target")}
    for v in result.values():
        assert sorted(v) == list(range(371,416))
    return result


def figure():
    report = json.loads((ROOT/"matched/summary.json").read_text())
    assert str(report["primary"]["seed"]) == SEED and report["primary"]["local_match"]
    records = {r["branch"]:r for r in report["primary_detail"]}
    history = samples(ROOT/"timeline.csv")["original"]
    data = samples(ROOT/"matched/timeline.csv")
    assert set(data) == {"original", *BRANCHES}
    for step, r in history.items():
        assert all(abs(v-data["original"][step][k]) < 1e-5 for k,v in r.items())
    first = records["original"]["first_hand_drop"]
    last = records["original"]["first_command_drop"]
    assert (first,last)==(397,401)
    replay = data["issued"]
    assert (records["issued"]["first_j3_near"],records["issued"]["first_j4_near"])==(396,392)
    for name in ("tip_mm","command_mm"):
        peak, event = -1e6, None
        for t in range(371,416):
            peak = max(peak,history[t][name])
            if peak-history[t][name] >= 10:
                event = t
                break
        assert event == (first if name=="tip_mm" else last)

    title = f"右手比高度指令早 {last-first} 步明显下探"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title description">',
           f'<title id="title">布局 {SEED} · {title}</title>',
           '<desc id="description">原始轨迹中，右手与高度指令分别在第397步和第401步首次较此前峰值降低至少10毫米。原指令重放时右臂关节4和3先后接近限位。六种开环重放中，锚定位置和同时锁定姿态两组均通过末15步检查，组合组保持的最低高度更高。</desc>',
           '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, WenQuanYi Micro Hei, sans-serif">']

    def rect(x,y,w,h,color,r=0):
        out.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" fill="{color}"/>')

    def txt(x,y,s,size=21,color=INK,weight=400,anchor="start"):
        out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')

    def line(x1,y1,x2,y2,color=LINE,w=1.5,dash=""):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{color}" stroke-width="{w}"{attr}/>')

    def dot(x,y,color,r=7):
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="white" stroke-width="2.5"/>')

    def draw(seq,key,X,Y,color,width=4,dash="",start=371,end=415):
        points = " ".join(f'{X(t):.1f},{Y(seq[t][key]):.1f}' for t in range(start,end+1))
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{points}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke="{color}" stroke-width="{width}"{attr}/>')

    def legend(x,y,label,color,dash=""):
        line(x,y-7,x+43,y-7,color,4,dash)
        txt(x+53,y,label,21,color,600)

    def section(y,n,label):
        txt(56,y,n,23,BLUE,700)
        txt(110,y,label,27,INK,700)

    rect(0,0,W,H,"#FFFFFF")
    rect(0,0,W,9,INK)
    txt(55,70,title,43,INK,700)
    txt(1445,65,f"V0.5.4   /   布局 {SEED}   /   绿块",24,MUTED,600,"end")
    txt(57,112,"明显下探指首次较此前峰值下降至少 10 毫米。高度均相对于原始第 20 步的绿块中心。",23,MUTED)
    line(55,138,1445,138,LINE,2)
    section(183,"01","原始轨迹   ·   高度（毫米）")
    legend(790,182,"实测右手夹持点",BLUE)
    legend(1058,182,"高度指令",ORANGE,"12 8")
    legend(1273,182,"绿块中心",GREEN)

    X = lambda t:115+(t-371)*(1300/44)
    Y = lambda v:504-3.13*v
    x1, x2 = X(first), X(last)
    rect(x1,Y(80),x2-x1,504-Y(80),"#FFF2D9")
    for value in (0,20,40,60,80):
        line(115,Y(value),1415,Y(value))
        txt(93,Y(value)+7,value,20,MUTED,400,"end")
    for t in (371,375,380,385,390,395,400,405,410,415):
        line(X(t),504,X(t),512,"#94ABBF",1.5)
        txt(X(t),539,t,20,MUTED,400,"middle")
    for x,color in ((x1,BLUE),(x2,ORANGE)):
        line(x,233,x,504,color,2,"5 5")
    line(x1,227,x2,227,INK,2)
    line(x1,221,x1,233,INK,2)
    line(x2,221,x2,233,INK,2)
    txt(x1-16,235,"第 397 步   手位下降",23,BLUE,700,"end")
    txt(x2+16,235,"第 401 步   指令下降",23,ORANGE,700)
    rect((x1+x2)/2-30,209,60,32,"#FFFFFF")
    txt((x1+x2)/2,234,f"{last-first} 步",22,INK,700,"middle")
    draw(history,"block_mm",X,Y,GREEN,4.8)
    draw(history,"tip_mm",X,Y,BLUE,4.8)
    draw(history,"command_mm",X,Y,ORANGE,4,"12 8")
    dot(x1,Y(history[first]["tip_mm"]),BLUE,8)
    dot(x2,Y(history[last]["command_mm"]),ORANGE,8)
    rect(54,559,1392,51,"#EFF5FC",8)
    h = history[first]
    txt(78,593,f"第 397 步，右手实测 {h['tip_mm']:.1f} 毫米，指令仍为 {h['command_mm']:.1f} 毫米。绿块同步下降，手与块的间距为 {h['gap_mm']:.1f} 毫米。",23,INK,600)

    section(658,"02","原指令重放   ·   右臂关节角（弧度）")
    legend(860,657,"实测角",BLUE)
    legend(1062,657,"目标角",ORANGE,"10 7")
    legend(1271,657,"名义限位",RED,"4 6")
    line(750,685,750,993,LINE,1.5)
    for k,offset,lo,hi,limit,ticks,name in (
            ("j3",0,-3.14,-2.14,-2.792,(-3.1,-2.8,-2.5,-2.2),"下限"),
            ("j4",708,1.28,1.80,1.571,(1.3,1.45,1.6,1.75),"上限")):
        Xj = lambda t:offset+137+(t-385)*22.4
        Yj = lambda v:903-167*(v-lo)/(hi-lo)
        t0 = records["issued"][f"first_{k}_near"]
        txt(offset+66,707,f"关节 {k[-1]}    第 {t0} 步接近{name} {limit:.3f}",24,INK,600)
        rect(Xj(385),Yj(limit) if name=="下限" else Yj(hi),560,abs(Yj(limit)-Yj(lo if name=="下限" else hi)),"#FFF1F2")
        for v in ticks:
            line(Xj(385),Yj(v),Xj(410),Yj(v))
            txt(offset+121,Yj(v)+6,f"{v:g}",19,MUTED,400,"end")
        for t in (385,390,395,400,405,410):
            txt(Xj(t),933,t,19,MUTED,400,"middle")
        line(Xj(385),Yj(limit),Xj(410),Yj(limit),RED,2.4,"4 6")
        line(Xj(first),Yj(hi),Xj(first),Yj(lo),"#8EA5BE",1.8,"4 4")
        for field,color,dash in ((k+"_target",ORANGE,"10 7"),(k,BLUE,"")):
            draw(replay,field,Xj,Yj,color,3.8,dash,385,410)
            dot(Xj(first),Yj(replay[first][field]),color,6)
        txt(offset+66,977,f"第 397 步    实测 {replay[first][k]:.3f}    目标 {replay[first][k+'_target']:.3f}",22,INK,600)

    line(55,1008,1445,1008,LINE,2)
    section(1053,"03","同起点重放   ·   末 15 步夹持检查")
    txt(1445,1052,"第 401 至 415 步     绿色合格，浅灰未达标",21,MUTED,400,"end")
    for x,label,anchor in ((76,"干预方式","start"),(581,"逐步结果","middle"),
                           (952,"合格步数","end"),(1184,"最低抬高","end"),(1417,"手位最大下降","end")):
        txt(x,1094,label,21,MUTED,600,anchor)
    for i,(k,name) in enumerate(BRANCHES.items()):
        y = 1129+43*i
        r,seq = records[k],data[k]
        held = [seq[t]["block_mm"]>=20 and seq[t]["gap_mm"]<40 for t in range(401,416)]
        assert sum(held)==r["tail15_pass_steps"]
        assert abs(min(seq[t]["block_mm"] for t in range(401,416))-r["tail_min_block_mm"])<1.e-5
        rect(54,y-25,1392,42,"#E1F5EF" if k=="both" else ("#F4F7FA" if i%2==0 else "#FFFFFF"),5)
        txt(76,y+4,name,22,INK,700 if k=="both" else 500)
        for j,ok in enumerate(held):
            rect(384+26*j+4*(j//5),y-15,22,21,GREEN if ok else "#CBD7E3",3)
        txt(952,y+4,f"{sum(held)} / 15",22,GREEN if all(held) else INK,600,"end")
        txt(1184,y+4,f"{r['tail_min_block_mm']:.1f} 毫米",22,INK,600,"end")
        drop = r["tip_peak_drop_mm"]
        txt(1417,y+4,("＜0.01" if drop<.01 else f"{drop:.1f}")+" 毫米",22,INK,600,"end")
    notes = [
        "逐步合格要求绿块中心抬高至少 20 毫米，且手与块的间距小于 40 毫米。手位最大下降按第 371 至 415 步计算。",
        "重放从原第 300 步的姿态、零速度开始。第 370 步绿块与夹持点的位置偏差分别为 %.2f 和 %.2f 毫米。" %
        (report["primary"]["green_370_mm"],report["primary"]["right_370_mm"]),
        "横轴均为控制步。关节接近限位的阈值为 0.02 弧度。原轨迹未保存关节目标，图 02 和 03 仅展示开环重放。"]
    for i,s in enumerate(notes):
        txt(57,1403+36*i,s,20,MUTED)
    out.append("</g></svg>")
    svg = "\n".join(out)+"\n"
    ET.fromstring(svg)
    return svg


if __name__=="__main__":
    p=ROOT/"diagnosis.svg"
    p.write_text(figure(),encoding="utf-8")
    print(p,p.stat().st_size)
