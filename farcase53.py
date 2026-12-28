"""Post-hoc physical follow-through and observed wrist retention for the discovery example."""
from pathlib import Path
import numpy as np
import json
from score51 import _tcp
from audit53 import csv_table
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
OUT=Path('runs/v052far_report')
S=8777485
@lru_cache(None)
def font(n):return ImageFont.truetype('/usr/share/fonts/wqy-microhei/wqy-microhei.ttc',2*n)
def main():
    obs={}
    rows=[]
    for g,tag in [('Full','v052p'),('Hold','v052reg')]:
        d=Path('runs')/f'{tag}_test_{g}_0_0'
        slot=json.loads((d/'config.json').read_text())['seeds'].index(S)
        seq=[v for v in map(json.loads,(d/'trace.jsonl').open()) if v['i']==slot]
        target=np.load(d/'centers.npy')[:,slot,0]
        measured=np.load(d/'measured.npy')[:,slot,7:]
        cmd=np.array([v['sent'] for v in seq]).reshape(-1,14)[:,7:]
        z=target[19,2]
        h=np.column_stack([_tcp(cmd)[:,2],_tcp(measured)[:,2],target[:,2]])*1000-1000*z
        obs[g]=h
        for i,(a,b,c) in enumerate(h):
            rows.append(dict(group=g,step=i+1,requested_mm=a,measured_mm=b,block_mm=c,
                  opening=measured[i,6],issued=cmd[i,6],pin=bool(seq[i//5].get('pinned'))))
    OUT.mkdir(exist_ok=True)
    csv_table(OUT/'example.csv',rows)
    im=Image.new('RGB',(3120,1540),'#f5f8fa')
    d=ImageDraw.Draw(im)
    def lab(x,y,s,n=23,color='#142e47',anchor='lm'):d.text((2*x,2*y),s,font=font(n),fill=color,anchor=anchor)
    def line(x,y,u,v,t='#c9dbe6',k=2):d.line((2*x,2*y,2*u,2*v),fill=t,width=k)
    colors=['#395bb0','#ca5c1d','#007061']
    lab(44,49,'布局 8777485   /   红块已经抓起，为什么又回到桌面？',39)
    lab(44,104,'从闭爪到检查结束，比较指令、实际夹持点和积木高度。以积木落稳时的中心高度为零，单位为毫米。',24)
    for j,s in enumerate(['夹持点指令','实测夹持点','红块中心']):
        x=48+320*j
        line(x,163,x+62,163,colors[j],9)
        lab(x+79,164,s,26,colors[j])
    for k,(g,h) in enumerate(obs.items()):
        x=37+752*k
        lab(x+21,226,'Full    持续生成动作' if not k else 'Hold    检查期固定实测姿态',30)
        X=lambda s:x+68+(s-80)*10.15
        Y=lambda a:576-a*4.1
        d.rectangle((2*X(115),2*268,2*X(140),2*628),fill='#dfebf2')
        for i in [0,20,40,60]:
            line(X(80),Y(i),X(140),Y(i))
            lab(X(80)-14,Y(i),str(i),21,anchor='rm')
        for i in [80,95,105,115,125,135,140]:
            lab(X(i),644,str(i),21,anchor='mm')
        for j,c in enumerate(colors):
            pts=[(2*X(i),2*Y(h[i-1,j])) for i in range(80,141)]
            d.line(pts,fill=c,width=7)
        lab(x+70,695,f'第 140 步    红块抬高 {abs(h[-1,2]) if abs(h[-1,2])<.5 else h[-1,2]:.1f} mm',23)
    lab(44,744,'横轴为仿真步数，阴影为第 115 步之后的检查期。此例用于故障回归，独立效果另用 20 个较远的新布局评估。',22,'#526875')
    im.resize((1560,770),Image.Resampling.LANCZOS).save(OUT/'example.png')
if __name__=='__main__':main()
