"""Offline vs closed loop. Plot directly from the audited summary files."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import json
root=Path('runs/v051_report')
@lru_cache(None)
def font(size):
    return ImageFont.truetype('/usr/share/fonts/wqy-microhei/wqy-microhei.ttc',size*2)

def main():
    load=lambda k:json.loads((root/(k+'.json')).read_text())
    offline=load('effects')['offline']
    scores=load('picks')['summary']
    data=load('motion')['groups']
    w,h=1640,986
    bg='#f3f6f8'
    im=Image.new('RGB',(w*2,h*2),bg)
    d=ImageDraw.Draw(im)
    ink='#143049'
    gray='#4d6375'
    teal='#047568'
    blue='#3c6e9c'
    amber='#b65b27'
    def txt(x,y,t,size=25,color=ink,a='lm'):
        d.text((2*x,2*y),t,font=font(size),fill=color,anchor=a)
    def rect(x,y,u,v,fill):
        d.rectangle((2*x,2*y,2*u,2*v),fill)
    def bar(x,y,value,cap,col,width):
        rect(x,y-8,x+width,y+8,'#dfe8ee')
        if value>0:rect(x,y-8,x+width*value/cap,y+8,col)
    rect(0,0,w,141,ink)
    txt(50,47,'从模仿示范到实际抓取',43,'white')
    txt(51,103,'A10    /    官方 sort_blocks 仿真    ·    20 个布局，每个布局分别指定红块和绿块    ·    完整双臂指令',25,'#d4e8f2')
    txt(1580,51,'V0.5.1   →   V0.5.2',29,'#83e1ce','rm')
    for x,k in [(50,'模型与更新范围'),(423,'仿真离线误差 ↓'),(790,'曾靠近目标'),(1110,'稳定抓对'),(1430,'结束仍持有')]:
        txt(x,183,k,26)
    for x,k in [(50,'闭环固定种子 601'),(423,'平均绝对误差   0 – 0.5'),(790,'三维距离 ≤ 40 mm'),(1110,'连续 15 步达标'),(1430,'成功且保持')]:
        txt(x,222,k,20,gray)
    order=[('T0','原技能 INTACT'),('T1','仅条件头'),('T2','仅 Actor'),('T3','条件头 + Actor'),('T4','再加动作编码器'),('BC0','原技能 BC'),('BC','同数据续训'),('geometry','几何参考')]
    for i,(k,t) in enumerate(order):
        m={'T0':'skill_intact','BC0':'skill_bc'}.get(k,k)
        z=scores[('geometry_' if m=='geometry' else 'free_')+m]
        n=data[m]['n_actual']
        assert z['n']==40 and z['final']<=z['wins']<=n
        y=282+74*i
        rect(31,y-34,1609,y+34,'#e0f3ee' if k=='T3' else '#e9eef4' if k=='geometry' else '#ffffff')
        txt(50,y,k if k!='geometry' else '参考',27,teal if k=='T3' else ink)
        txt(142,y,t,24,ink)
        if k in offline:
            v=offline[k]['sim']
            bar(423,y,v,.5,blue,200)
            txt(738,y,f'{v:.4f}',26,ink,'rm')
        else:txt(423,y,'未训练',23,gray)
        for x,width,value,col in [(790,170,n,blue),(1110,165,z['wins'],teal)]:
            bar(x,y,value,40,col,width)
            txt(x+width+98,y,str(value)+'/40',25,ink,'rm')
        txt(1493,y,str(z['final'])+'/40',25,ink,'mm')
    txt(48,886,'离线按 23 个仿真验证布局等权平均。更新组取三个训练种子的均值，越低越好。',23,gray)
    txt(48,928,'靠近只看逐步夹持点与目标块的距离。抓对还需提起至少 20 毫米并稳定保持。末次持有检查在第 135 步。',23,gray)
    im.resize((w,h),Image.Resampling.LANCZOS).save(root/'ablation.png')
if __name__=='__main__':main()
