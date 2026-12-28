"""Synchronized official front-view playback of the FIRST selected designated layout."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from score51 import _tcp
from readscore51 import score_run

OUT=Path('runs/v051_report')
FONT='/usr/share/fonts/wqy-microhei/wqy-microhei.ttc'
NAVY='#10273a'
DIM='#b6c9d9'
WHITE='#f8fbff'
MINT='#76e3cf'
GOLD='#ffce80'
RED='#ff8687'
methods=[('geometry_geometry','几何参考'),('free_skill_intact','原始技能头 + 冻结 Actor'),('free_T3','联合微调技能头与 Actor')]
@lru_cache(None)
def font(n):return ImageFont.truetype(FONT,n)
def label(d,x,y,text,n=22,color=WHITE,anchor='lm'):
    d.text((x,y),text,font=font(n),anchor=anchor,fill=color)
def clip(m,c):
    root=Path('runs')/f'v051_probe_{m}_0_{c}'
    rows=[r for r in map(json.loads,(root/'trace.jsonl').open()) if r['i']==0]
    score=score_run(root)[0]
    assert len(rows)==28 and rows[-1]['color']==c
    tcp=_tcp(np.array([r['obs'] for r in rows])[:,7:])
    centers=np.load(root/'centers.npy')[:,0,c]
    delta=np.linalg.norm(tcp[1:]-centers[4::5][:-1],axis=-1)*1000
    height=(centers[4::5,2]-centers[19,2])*1000
    height[np.abs(height)<.5]=0.
    return root,score,delta,height
def draw(clips,q,end=False):
    W,H=1920,1080
    canvas=Image.new('RGB',(W,H),NAVY)
    d=ImageDraw.Draw(canvas)
    seed=clips[0][1]['seed']
    assert all(x[1]['seed']==seed for x in clips)
    label(d,28,42,'指定抓取    /    同一布局，分别要求抓红块和绿块',36)
    label(d,W-30,44,f'布局 {seed}     ·     第 {q*5} 步     ·     {5*q/30:.2f} 秒',24,MINT,'rm')
    for k,(root,r,distance,height) in enumerate(clips):
        i,j=k%3,k//3
        x,y=24+630*i,148+436*j
        if not j:
            label(d,x+306,109,methods[i][1],27,MINT if i==2 else WHITE,'mm')
        img=Image.open(root/f'0_{q:03}_0.jpg').convert('RGB').resize((612,344),Image.Resampling.LANCZOS)
        canvas.paste(img,(x,y))
        d.rectangle((x,y,x+128,y+42),fill='#a2323b' if j==0 else '#006c56')
        label(d,x+64,y+21,'指定红块' if j==0 else '指定绿块',21,WHITE,'mm')
        if q>=4:
            label(d,x+4,y+369,f'夹持点距离  {distance[q-1]:.0f} mm      目标抬升  {height[q-1]:+.0f} mm',21,DIM)
        if end:
            message='抓对并保持' if r['success'] and r['held_at_last'] else '曾稳定抓对，随后失去' if r['success'] else '错色或多抓' if r['wrong'] else '未稳定抓起'
            label(d,x+4,y+403,message,24,MINT if r['success'] else GOLD)
    d.rectangle((24,1012,1895,1017),fill='#456478')
    d.rectangle((24,1012,24+int(1871*q/28),1017),fill=MINT)
    label(d,26,1048,'官方仿真原始前视图  /  固定右臂与阶段时钟  /  每 5 步观测一次  /  距离和抬升由物理记录事后计算  /  仅作个例展示',21,DIM)
    return canvas
def main():
    import imageio_ffmpeg as ff
    clips=[clip(m,c) for c in (0,2) for m,_ in methods]
    OUT.mkdir(exist_ok=True)
    draw(clips,27,True).save(OUT/'comparison.png')
    file=OUT/'comparison.mp4'
    w=ff.write_frames(str(file),(1920,1080),fps=6,codec='libx264',pix_fmt_in='rgb24',
        pix_fmt_out='yuv420p',quality=8,macro_block_size=2,output_params=['-threads','2','-movflags','+faststart'])
    w.send(None)
    try:
        for q in range(28+12):w.send(draw(clips,min(q,27),q>=28).tobytes())
    finally:w.close()
    frames,duration=ff.count_frames_and_secs(str(file))
    assert frames==40
    print(file,frames,duration)
if __name__=='__main__':main()
