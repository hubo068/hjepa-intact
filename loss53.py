"""Independent reach panel. Contrast tracking loss with in-hand loss."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from farcase53 import font
from audit53 import load,csv_table
from score51 import _tcp
def main():
    dest=Path('runs/v052p_diagnostics')
    dest.mkdir(exist_ok=True)
    jobs=load('logs/v052far_plan.json')['jobs']
    im=Image.new('RGB',(3200,1540),'#f3f7fa')
    d=ImageDraw.Draw(im)
    ink='#15324a'
    slate='#526375'
    hand='#155daf'
    block='#bc5218'
    def lab(x,y,s,n=23,color=ink,anchor='lm'):
        d.text((x*2,y*2),s,font=font(n),fill=color,anchor=anchor)
    def line(a,b,c,e,color='#d3e0eb',w=2):d.line((2*a,2*b,2*c,2*e),fill=color,width=w)
    lab(39,46,'失去持有证据的两种情况',40)
    lab(39,106,'较远布局   /   高度以积木第 20 步的中心为零点，单位为毫米。曲线取自每个物理步的实际观测。',24,slate)
    for x,color,title in [(42,hand,'右手夹持点高度'),(379,block,'积木中心高度')]:
        line(x,160,x+59,160,color,9)
        lab(x+75,160,title,25)
    lab(998,160,'背景色标出第 115 步之后的检查期',23,slate)
    rows=[]
    for k,(label,seed,c,title) in enumerate([('Full',10115234,2,'手和绿块一起下降'),('Hold',10581892,0,'手部几乎不动，红块脱离')]):
        job,=[j for j in jobs if j['label']==label and j['color']==c and seed in j['seeds']]
        folder=Path('runs')/job['name']
        i=job['seeds'].index(seed)
        m=np.load(folder/'measured.npy')[:,i,7:]
        p=np.load(folder/'centers.npy')[:,i,c]
        t=_tcp(m)
        h=(np.column_stack([t[:,2],p[:,2]])-p[19,2])*1000
        gap=np.linalg.norm(p-t,axis=1)*1000
        x0=42+780*k
        lab(x0,235,f'{label}   /   {seed}     {title}',28)
        X=lambda s:x0+68+(s-95)*14.1
        Y=lambda mm:554-4.18*mm
        d.rectangle((int(2*X(115)),520,int(2*X(140)),1184),fill='#deebf3')
        for height in [0,20,40,60]:
            y=Y(height)
            line(X(95),y,X(140),y,'#afc6d4' if height==20 else '#d3e0eb',3 if height==20 else 2)
            lab(X(95)-16,y,str(height),21,slate,'rm')
        for step in [95,105,115,125,135,140]:
            lab(X(step),614,str(step),21,slate,'mm')
        for j,col in enumerate((hand,block)):
            d.line([(2*X(s),2*Y(h[s-1,j])) for s in range(95,141)],fill=col,width=7)
        lab(x0+8,674,f'第 140 步   物体高度 {h[-1,1]:.1f} mm     手与物体相距 {gap[-1]:.1f} mm',23)
        for s in range(94,140):
            rows.append(dict(label=label,seed=seed,color=c,step=s+1,hand_height_mm=h[s,0],block_height_mm=h[s,1],gap_mm=gap[s],jaw=m[s,6]))
    lab(40,735,'两个示例来自不同布局，用于识别失效类型。归因于保持策略的效果须查看同一布局配对的完整比较。',22,slate)
    csv_table(dest/'loss.csv',rows)
    im.resize((1600,770),Image.Resampling.LANCZOS).save(dest/'loss.png')
if __name__=='__main__':main()
