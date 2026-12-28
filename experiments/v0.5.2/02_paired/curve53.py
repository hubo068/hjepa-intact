"""Measured trajectories in physical time, with no smoothing.
Mean binary outcomes and medians by fixed frame for three prespecified controls.
"""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from score51 import _tcp
from audit53 import load,csv_table
import numpy as np
out=Path('runs/v052p_report')
groups={'Old':('上轮 T3','#bd582e'),'Geo':('几何参考','#425f99'),'Full':('联合微调','#00796a')}
@lru_cache(None)
def font(n):return ImageFont.truetype('/usr/share/fonts/wqy-microhei/wqy-microhei.ttc',int(n*2))
def curves(g):
    trials=[]
    for j in load('logs/v052p_plan.json')['jobs']:
        if j['split']!='test' or j['label']!=g:continue
        d=Path('runs')/j['name']
        assert Path('logs',j['name']+'.exit').read_text().strip()=='0'
        xyz=np.load(d/'centers.npy')[:,:,j['color']]
        state=np.load(d/'measured.npy')[:,:,7:]
        tcp=_tcp(state.reshape(-1,7)).reshape(140,10,3)
        gap=np.linalg.norm(xyz-tcp,axis=2)*1000
        z=(xyz[:,:,2]-xyz[19,None,:,2])*1000
        trials.append(np.stack([gap,state[:,:,6],z],axis=2))
    a=np.concatenate(trials,axis=1)
    assert a.shape==(140,40,3)
    return np.median(a,axis=1)[19:]
def main():
    stats={k:curves(k) for k in groups}
    records=[dict(group=k,step=i+20,dist_mm=float(u),jaw=float(v),lift_mm=float(w))
        for k,t in stats.items() for i,(u,v,w) in enumerate(t)]
    out.mkdir(exist_ok=True)
    csv_table(out/'curves.csv',records)
    im=Image.new('RGB',(3420,1780),'#f6f8fa')
    d=ImageDraw.Draw(im)
    color='#142e47'
    def rect(x,y,w,h,c):d.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
    def lab(x,y,t,n=24,c=color,anchor='lm'):d.text((2*x,2*y),t,font=font(n),fill=c,anchor=anchor)
    def line(x,y,u,v,c='#ccdae4',width=2):d.line((2*x,2*y,2*u,2*v),fill=c,width=width)
    lab(46,54,'接近、闭合与抬升时，机械臂和积木如何运动？',40)
    lab(46,113,'每步取 40 次闭环试验的中位数，横轴为仿真步数。灰蓝底为预定闭合和夹紧阶段，绿色底为最终检查。',24,'#485f72')
    for i,(name,c) in enumerate(groups.values()):
        x=49+i*261
        line(x,177,x+60,177,c,9)
        lab(x+77,177,name,26,c)
    for k,(title,lo,hi) in enumerate([('夹持点到目标中心 / 毫米',0,400),('夹爪开度 / 仿真单位',0,5),('目标积木抬升 / 毫米',-4,76)]):
        x=33+554*k
        rect(x,228,534,528,'white')
        lab(x+20,268,title,27)
        X=lambda q: x+77+(q-20)*3.55
        Y=lambda v:673-335*(v-lo)/(hi-lo)
        rect(X(80),326,15*3.55,347,'#e2ecf3')
        rect(X(115),326,25*3.55,347,'#e3f3eb')
        for y in np.linspace(lo,hi,5):
            line(X(20),Y(y),X(140),Y(y))
            lab(X(20)-9,Y(y),f'{y:g}',19,'#506478','rm')
        for t in (20,50,80,95,115,140):
            lab(X(t),705,str(t),20,'#506478','mm')
        for j,(g,v) in enumerate(stats.items()):
            points=[(2*X(i+20),2*Y(float(y))) for i,y in enumerate(v[:,k])]
            if min(y for _,y in points)<2*300 or max(y for _,y in points)>2*685:raise ValueError((g,k))
            if g=='Full':
                for f in range(0,120,4):d.line(points[f:f+3],fill=groups[g][1],width=9)
            else:d.line(points,fill=groups[g][1],width=7)
    lab(46,802,'距离按每步实测夹持点和当前物体中心计算。夹爪开度越小越闭合。抬升以第 20 步为基准。',24)
    lab(46,847,'联合微调以虚线显示。两条曲线接近只代表中位数接近，抓错、抓空和保持失败需逐次核查。',23,'#496273')
    im.resize((1710,890),Image.Resampling.LANCZOS).save(out/'curves.png')
if __name__=='__main__':main()
