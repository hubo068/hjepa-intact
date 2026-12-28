"""Offline plot of green-brick centre height and actually executed recovery actions."""
from PIL import Image,ImageDraw
from plot45 import font,S,ink,light,teal,coral,ochre,OUT
from learn45 import label
from guard45 import RUNS
from pathlib import Path
import json


def build():
    items=json.loads((OUT/'post.json').read_text())['rows']
    img=Image.new('RGB',(1180*S,880*S),'#f8fbfa')
    d=ImageDraw.Draw(img)
    def text(x,y,t,px=16,col=ink,anchor='lm'):
        d.text((int(x*S),int(y*S)),t,font=font(px),fill=col,anchor=anchor)
    def line(pts,col='#d8e1e5',w=1):
        d.line([(round(x*S),round(y*S)) for x,y in pts],fill=col,width=w*S,joint='curve')
    text(40,39,'夹持保护复测   /   模型报警时，绿块还在夹爪里吗？',28)
    text(40,81,'纵轴为绿块中心相对桌面静置状态的高度（毫米）。每 5 步采样一次，仿真每秒 30 步。',17,light)
    text(155,132,'INTACT 恢复头',22)
    text(661,132,'INTACT 恢复头 + 夹持保护',22)
    for k,(variant,run) in enumerate(RUNS.items()):
        logs=[json.loads(t) for t in (Path('runs')/run/'trace.jsonl').read_text().splitlines()]
        for j,seed in enumerate((49270,652147,152389)):
            r=next(x for x in items if x['variant']==variant and x['seed']==seed)
            rows=[x for x in logs if x['i']==r['i']]
            base=326+j*208
            left=155+k*506
            X=lambda t:left+439*t/600
            Y=lambda h:base-h*1.62
            if not k:
                text(28,base-89,'布局',15,light)
                text(28,base-59,str(seed),21)
            ok=r['success']
            text(left,base-150,str(r['steps'])+' 步通过' if ok else '600 步超时',17,teal if ok else coral,'lm')
            for h in [0,30,60]:
                line([(left,Y(h)),(X(600),Y(h))])
                text(left-9,Y(h),str(h),13,light,'rm')
            for t in range(0,601,150):
                line([(X(t),Y(75)),(X(t),Y(0))],'#e1e7e8')
                text(X(t),base+16,str(t),13,light,'mm')
            pts=[(X(5*x['q']),Y(1000*label(x)[2][2])) for x in rows if x['q']>=4]
            line(pts,ink,2)
            actions=[(x,e) for x in rows for e in x['events'] if e.get('color')=='green' and
                     (e['kind']=='retain' or (e['kind'] in ('grasp','lost_contact') and
                         e.get('verdict') in ('empty','lost_contact')))]
            if actions:
                x,e=actions[0]
                step=x['q']*5
                h=label(x)[2][2]*1000
                keep=e['kind']=='retain'
                color=teal if keep else coral
                xx,yy=X(step),Y(h)
                line([(xx,yy),(xx,Y(78))],color)
                d.ellipse([(xx-4)*S,(yy-4)*S,(xx+4)*S,(yy+4)*S],fill=color)
                text(xx,Y(87),('%d 步  '%step)+('保持夹持' if keep else '启动恢复'),15,color,'mm')
    text(40,810,'仅展示三个已知布局。标记为绿块首次触发的恢复或保留决定，曲线截于首回合末次查询。',16,light)
    text(40,843,'成败按官方三色分拣判定。高度由仿真位姿事后换算，在线决策不读取积木位姿。',16,light)
    img.resize((1770,1320),Image.Resampling.LANCZOS).save(OUT/'paired.png')


if __name__=='__main__':
    build()
