"""Render measured trajectories offline. Never imported by the policy."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from functools import lru_cache
import numpy as np,json

ROOT=Path('runs')
OUT=ROOT/'v045_report'
ink='#153349'; light='#456172'; coral='#c44437'; teal='#03736c'; ochre='#ad680c'
S=2
@lru_cache(None)
def font(size):
    return ImageFont.truetype('/usr/share/fonts/wqy-microhei/wqy-microhei.ttc',size*S)

def build():
    width,height=1200,820
    img=Image.new('RGB',(width*S,height*S),'#fafcfb')
    draw=ImageDraw.Draw(img)
    def text(x,y,t,px=17,col=ink,anchor='lm'):
        draw.text((x*S,y*S),t,font=font(px),fill=col,anchor=anchor)
    def line(pts,col='#d8e1e5',w=1):
        draw.line([(round(x*S),round(y*S)) for x,y in pts],fill=col,width=w*S,joint='curve')
    def mark(x,y,col):
        draw.ellipse([(x-4)*S,(y-4)*S,(x+4)*S,(y+4)*S],fill=col)
    text(41,42,'布局 49270   /   同一块红积木，三条通过路线',30)
    text(41,89,'每条曲线表示积木底面相对第 20 步的高度，单位为毫米。垂线标出控制器的关键动作。',18,light)
    for j,(slot,name,detail,marks) in enumerate([
        (0,'换向直抓','右臂先抓红块',[(100,'提起红块'),(155,'已放置')]),
        (3,'先清障','左臂先抓黄块',[(110,'提起黄块'),(245,'提起红块')]),
        (1,'桌面中转','左臂放下，右臂再抓',[(100,'左臂提起'),(190,'重新定位'),(270,'右臂提起'),(345,'已放置')])]):
        t=ROOT/'v045_arm'
        result=json.loads((t/'results.json').read_text())[slot]
        assert result['success']
        xy=np.load(t/'brick_xyz.npy')[:result['steps']-1,slot]
        base=279+200*j
        X=lambda step:265+897*step/600
        Y=lambda mm:base-mm*1.66
        text(40,base-96,name,24)
        text(40,base-57,detail,16,light)
        text(40,base-21,str(result['steps'])+' 步达标',20,teal)
        for h in (0,30,60):
            line([(X(0),Y(h)),(X(600),Y(h))])
            text(249,Y(h),str(h),15,light,'rm')
        for step in range(0,601,100):
            line([(X(step),Y(72)),(X(step),Y(0))],'#e1e7e8')
            if j==2:text(X(step),base+23,str(step),16,light,'mm')
        for c,color in [(1,ochre),(0,coral)]:
            h=(xy[:,c,2]-xy[19,c,2])*1e3
            line([(X(i+1),Y(y)) for i,y in enumerate(h) if i>=19],color,2)
            mark(X(len(h)),Y(h[-1]),color)
        for step,caption in marks:
            c=1 if '黄块' in caption else 0
            col=ochre if c else coral
            y=Y((xy[step-1,c,2]-xy[19,c,2])*1e3)
            x=X(step)
            line([(x,y),(x,Y(76))],col)
            mark(x,y,col)
            text(x,Y(85),caption,16,col,'mm')
    text(710,738,'仿真步数（每秒 30 步）',17,ink,'mm')
    text(40,779,'红线为红块，棕线为黄块。曲线截于官方达标前一步，剔除了自动复位样本。绿块未绘出。',17,light)
    img.resize((1800,1230),Image.Resampling.LANCZOS).save(OUT/'routes.png')
if __name__=='__main__':build()
