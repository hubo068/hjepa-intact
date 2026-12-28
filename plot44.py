"""Plot physical measurements. No policy consumes these files."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def plot():
    root=Path('runs')
    report=root/'v044_report'
    S=2
    W,H=1250,836
    img=Image.new('RGB',(S*W,S*H),'#fafcfb')
    d=ImageDraw.Draw(img)
    fonts={k:ImageFont.truetype('/usr/share/fonts/wqy-microhei/wqy-microhei.ttc',S*k) for k in (15,16,17,18,20,22,25,30)}
    ink,light,red,teal,amber='#153349','#4b6375','#be4741','#03736c','#ad680c'
    def text(x,y,t,sz=17,col=ink,a='lm'):
        d.text((x*S,y*S),t,font=fonts[sz],fill=col,anchor=a)
    def line(pts,col='#d8e1e5',width=1):
        d.line([(int(x*S),int(y*S)) for x,y in pts],fill=col,width=width*S,joint='curve')
    def point(x,y,c):
        d.ellipse(((x-4)*S,(y-4)*S,(x+4)*S,(y+4)*S),fill=c)
    text(40,46,'从滑落到重抓   /   夹爪报警时，积木在哪里？',30)
    text(40,92,'纵轴是积木底面相对第 20 步的高度（毫米）。绿色标注取自仿真真值，橙色标注表示控制器依据传感器做出的判断。',18,light)
    records=json.loads((report/'development.json').read_text())['rows']+json.loads((report/'recovery.json').read_text())['rows']
    for j,(seed,case,variant,lo,hi,c,title,note) in enumerate([
            (13007,'clean','original',220,470,2,'旧版 · 13007','绿块滑落后未重抓'),
            (731,'clean','rules',220,495,2,'开发版 · 731','绿块滑落后重新放置'),
            (43,'weak','rules',60,220,0,'弱夹持 · 43','松爪前仍悬空')]):
        row=next(v for v in records if v['seed']==seed and v['case']==case and v['variant']==variant)
        xyz=np.load(root/row['run']/'brick_xyz.npy')[:,row['i'],c,2]
        heights=(xyz-xyz[19])*1e3
        baseline=291+205*j
        X=lambda t:278+(t-lo)*914/(hi-lo)
        Y=lambda h:baseline-1.78*h
        color=red if c==0 else teal
        text(40,baseline-99,title,22)
        text(40,baseline-56,note,18,color)
        text(40,baseline-19,'正常闭合  1.90' if j<2 else '减弱闭合  2.32',16,light)
        for h in (0,30,60):
            line([(X(lo),Y(h)),(X(hi),Y(h))])
            text(265,Y(h),str(h),16,light,'rm')
        for t in np.linspace(lo,hi,6,dtype=int):
            line([(X(t),Y(75)),(X(t),Y(0))],'#e1e8e9')
            text(X(t),baseline+22,str(t),16,light,'mm')
        line([(X(t),Y(heights[t-1])) for t in range(lo,hi+1)],color,3)
        marks=[]
        if j in (0,1):
            g=row['slips'][0]
            marks=[(g['drop_step'],'落回桌面' if j==0 else '滑落',color)]
            if j==1:marks+=[(g['detected'],'判失去接触',amber),(row['grasps'][2]['peak_step'],'重抓后抬升',teal)]
        else:
            marks=[(e['step'],'接触信号冲突' if e['kind']=='contact_conflict' else '判空并开始松爪',amber)
                   for e in row['events'] if e['kind'] in ('contact_conflict','lost_contact') and e['step']<150]
        for i,(t,label,col) in enumerate(marks):
            offset='rm' if i==0 and len(marks)>1 else ('lm' if i==1 else 'mm')
            x,y=X(t),Y(heights[t-1])
            line([(x,Y(75)),(x,y)],col)
            text(x,Y(84),f'{label}  {t}',16,col,offset)
            point(x,y,col)
    text(735,755,'各段横轴均为仿真步数（30 步 / 秒），显示的区间不同',17,ink,'mm')
    text(40,802,'取自独立回合。滑落要求积木先被抬高至少 20 毫米，并在保持闭合指令时降到 12 毫米以下。弱夹持误报单列。',17,light)
    img.resize((1875,1254),Image.Resampling.LANCZOS).save(report/'recovery.png')

if __name__=='__main__':plot()
