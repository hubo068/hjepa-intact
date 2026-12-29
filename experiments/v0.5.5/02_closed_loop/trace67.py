"""Plot the engineering case that motivated the separate margin experiment."""
from pathlib import Path
import json
import sys
from panel66 import Figure, INK, LIGHT, ACCENT

MARK = "#b3482e"
GREY = "#596d89"


def selected(trial, key):
    candidates = [r for r in trial[key]["rows"] if r["group"]=="I11" and
                  r["training"]==651 and r["seed"]==75781589]
    assert len(candidates)==1
    rows = candidates[0]["colors"]["green"]["trace"]
    assert [r[0] for r in rows]==list(range(371,461))
    return rows


def render(trial, folder):
    fig = Figure(1220, 875, "绿块下探时，夹爪接到了什么命令？",
                 "布局 75781589  ·  I11  ·  种子 651  ·  同一整局起点。竖向浅色带标出第 425 步。")
    panels = [selected(trial, key) for key in ("primary","new")]
    assert not any(abs(r[1]-r[2])>.01 for panel in panels for r in panel[42:55])

    def legend(x,y,color,txt,dash=False):
        style = 'stroke-dasharray="7,5"' if dash else ''
        fig.data.append(f'<path d="M{x} {y}h34" stroke="{color}" stroke-width="3" {style}/>')
        fig.text(x+42,y+6,txt,16)

    legend(80,205,GREY,"下发夹持中心",True)
    legend(282,205,MARK,"实测夹持中心")
    legend(468,205,ACCENT,"绿块中心")
    legend(81,546,GREY,"第 3 关节目标",True)
    legend(280,546,MARK,"第 3 关节实测")
    legend(479,546,"#8f6427","贴限判据",True)
    fig.text(1155,211,"相对落稳块中心高度（毫米）",16,LIGHT,500,"end")
    fig.text(1155,552,"右臂第 3 关节（弧度）",16,LIGHT,500,"end")
    for side, panel in enumerate(panels):
        left = 85+side*595
        fig.text(left,167,("原模型    ·    交接中断", "加入关节余量训练    ·    交接连续")[side],
                 21, MARK if not side else ACCENT, 700)
        def x(step):
            return left+480*(step-371)/89
        for upper in (True,False):
            if upper:
                top,h,lo,hi,ticks = 232,198,-20,100,(-20,0,20,40,60,80,100)
                curves = [(4,ACCENT,False),(3,MARK,False),(2,GREY,True)]
            else:
                top,h,lo,hi,ticks = 575,154,-3.8,-1.4,(-3.8,-3.2,-2.6,-2,-1.4)
                curves = [(7,MARK,False),(8,GREY,True)]
            def y(v):
                return top+h-h*(v-lo)/(hi-lo)
            fig.box(x(425)-5,top,10,h,"#fbe8c5")
            for v in ticks:
                fig.box(left,y(v),480,1,"#ccd9df")
                fig.text(left-12,y(v)+5,str(v),15,LIGHT,400,"end")
            for tick in (371,390,410,425,440,460):
                fig.text(x(tick),top+h+25,str(tick),15,INK if tick==425 else LIGHT,
                         700 if tick==425 else 400,"middle")
            edge = 20. if upper else -2.782
            fig.data.append(f'<path d="M{left} {y(edge)}h480" stroke="#8f6427" '
                            'stroke-width="1.6" stroke-dasharray="5,5"/>')
            for index,color,dash in curves:
                style = 'stroke-dasharray="8,5"' if dash else ''
                positions = " ".join(f"{x(r[0]):.1f},{y(r[index]):.1f}" for r in panel)
                fig.data.append(f'<polyline points="{positions}" stroke="{color}" stroke-width="2.6" '
                                f'fill="none" stroke-linejoin="round" {style}/>')
                fig.box(x(425)-4,y(panel[54][index])-4,8,8,color,4)
        t = panel[54]
        fig.text(left,492,f"第 425 步    下发 {t[2]:.1f}     实测 {t[3]:.1f}     块高 {t[4]:.1f} mm",17,INK,600)
        fig.text(left,791,f"第 425 步    目标 {t[8]:.3f}     实测 {t[7]:.3f} rad",17,INK,600)
    fig.box(32,808,1156,1,"#ccd9df")
    fig.text(32,844,"横轴为仿真控制步。上图虚线门槛为抬高 20 毫米，下图为 −2.782 弧度。该例用于诊断，未计入独立复核布局。",17,LIGHT)
    fig.save(folder/"V055_closed_loop_dip.svg")


if __name__=="__main__":
    render(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")),Path(sys.argv[2]))
