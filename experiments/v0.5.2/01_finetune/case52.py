"""Illustrative post hoc failure. Select the same step per policy for both commands."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from score51 import _tcp
from readscore51 import score_run
from film51 import font,label,OUT,NAVY,MINT,RED,GOLD,WHITE,DIM
def main():
    canvas=Image.new('RGB',(1584,1198),NAVY)
    d=ImageDraw.Draw(canvas)
    label(d,28,42,'布局 5052962   /   同一个起点，换目标后抓到了什么？',35)
    label(d,1554,43,'事后选取的失败案例',23,GOLD,'rm')
    for col,(m,name,q) in enumerate([('geometry_geometry','视觉几何参考',24),('free_T3','T3 条件头与 Actor 联合微调',21)]):
        x=22+col*784
        label(d,x+378,104,name+f'    ·    第 {5*q} 步',26,MINT,'mm')
        for i,c in enumerate([0,2]):
            y=135+i*500
            path=Path('runs')/f'v051_probe_{m}_0_{c}'
            r=score_run(path)[4]
            assert r['seed']==5052962 and r['color']==c
            obj=np.load(path/'centers.npy')[:,4]
            meas=np.load(path/'measured.npy')[:,4]
            j=q*5-1
            pt=_tcp(meas[j:j+1,7:])[0]
            high=(obj[j,:,2]-obj[19,:,2])*1000
            high[np.abs(high)<.5]=0.
            dist=np.linalg.norm(obj[j]-pt,axis=1)*1000
            frame=Image.open(path/f'4_{q:03}_0.jpg').convert('RGB').resize((756,425),Image.Resampling.LANCZOS)
            canvas.paste(frame,(x,y))
            d.rectangle((x,y,x+144,y+48),fill='#9f3541' if c==0 else '#056655')
            label(d,x+72,y+24,['要求抓红','要求抓绿'][i],22,WHITE,'mm')
            held=[k for k,v in r['per_color'].items() if v['stable']]
            assert len(held)==1
            color={'red':'红','green':'绿'}[held[0]]
            label(d,x+5,y+454,f'抓到{color}块',23,MINT if r['success'] else RED)
            label(d,x+140,y+454,f'红块抬高 {high[0]:.0f} mm，距手 {dist[0]:.0f} mm     绿块抬高 {high[2]:.0f} mm，距手 {dist[2]:.0f} mm',21,DIM)
    label(d,23,1158,'每列选取各自持有期的同一时刻。T3 两次都曾稳定抓住红块，随后均失去夹持。图中距离为实测夹持点到积木中心的三维距离。',21,DIM)
    canvas.save(OUT/'case5052962.png')
if __name__=='__main__':main()
