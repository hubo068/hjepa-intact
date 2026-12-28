"""A descriptive case chosen after the Head group. Second grasp only."""
import numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
from score51 import _tcp
from audit54 import save_rows,load
from report54 import Canvas,BLUE,RUST,TEAL,MUTED,INK
def draw_case(out):
    s=13669730
    plan=load("logs/v053_plan.json")
    jobs=[j for j in plan['jobs'] if s in j['seeds']]
    d=Canvas("红块脱离时，夹爪开度几乎没有变化","布局 13669730  /  首次人为张爪后进行第二次抓取。本图只看没有强制松爪的第二次尝试。",1000)
    for x,c,label in [(53,BLUE,'实测夹持点高度'),(501,RUST,'红块中心高度')]:
        d.rect(x,186,x+56,193,c);d.text(x+76,190,label,26)
    d.text(1062,190,'相对落稳高度  /  毫米',24,MUTED)
    seq=[]
    for k,(g,title) in enumerate([('Head','冻结 Actor'),('Full','联合微调'),('BC','行为克隆'),('Mean','均值模板')]):
        x0=48+860*(k%2);y=225+343*(k//2)
        d.rect(x0,y,x0+820,y+324,'white')
        j,=[q for q in jobs if q['label']==g]
        i=j['seeds'].index(s)
        loc=Path('runs')/j['name']
        a=load(loc/'results.json')[i]['attempts']
        d.text(x0+28,y+36,g+'   '+title,28,INK)
        if len(a)<2:
            d.text(x0+28,y+142,'首抓后未触发重试，无第二段轨迹',25,MUTED)
            continue
        assert j['colors'][i]==0 and a[-1]['end']==70
        record=np.load(loc/'measured.npy')[:,i,7:]
        p=np.load(loc/'centers.npy')[:,i,0]
        h=_tcp(record)
        v=np.column_stack([h[:,2],p[:,2]])*1000-1000*p[19,2]
        X=lambda step:x0+80+(step-310)*17
        Y=lambda z:y+224-z*2.05
        d.rect(X(325),y+64,X(350),y+237,'#e7f2f9')
        for n in [0,20,40,60]:
            d.text(x0+54,Y(n),str(n),18,MUTED,'rm')
            d.d.line([X(310)*2,Y(n)*2,X(350)*2,Y(n)*2],fill='#b9cbd9',width=3)
        for u in [310,320,330,340,350]:
            d.text(X(u),y+254,str(u),18,MUTED,'mm')
        for z,col in enumerate([BLUE,RUST]):
            d.d.line([(2*X(l),2*Y(v[l-1,z])) for l in range(310,351)],fill=col,width=6)
        isok=a[-1]['ok']
        d.text(x0+775,y+36,'连续持有' if isok else '未连续持有',24,TEAL if isok else RUST,'rm')
        d.text(x0+37,y+294,f'末步距离 {np.linalg.norm(h[-1]-p[-1])*1000:.1f} mm      第 316–350 步开度变化范围 {np.ptp(record[315:,6]):.3f}',22,INK)
        for l in range(310,351):
            seq.append(dict(seed=s,method=g,step=l,hand_mm=v[l-1,0],brick_mm=v[l-1,1],jaw=record[l-1,6]))
    d.text(49,954,'横轴为仿真步数，阴影为末段检查。该例按冻结组失手选取，四组总体比较另见主试验。',24,MUTED)
    save_rows(out/'case.csv',seq)
    d.output().save(out/'case.png')
if __name__=='__main__':draw_case(Path('runs/v53aux_report'))
