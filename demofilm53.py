"""Show actual same-layout, separately reset geometric training demonstrations."""
import json
from pathlib import Path
import numpy as np
from score51 import _tcp
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import imageio_ffmpeg as ff

OUT=Path('runs/v052p_report')
NAVY='#122b43'
GREEN='#7ce0c4'
WHITE='#ffffff'
DIM='#c9dbe6'
@lru_cache(None)
def font(size):
    return ImageFont.truetype('/usr/share/fonts/wqy-microhei/wqy-microhei.ttc',size)
def prepare(j):
    r=Path('runs')/j['name']
    c=j['color']
    obs=np.load(r/'measured.npy')[:,0,7:]
    pts=np.load(r/'centers.npy')[:,0,c]
    return r,np.linalg.norm(_tcp(obs)-pts,axis=1)*1000,(pts[:,2]-pts[19,2])*1000,obs[:,6]
def main():
    plan=json.loads(Path('logs/v052p_plan.json').read_text())
    seed=plan['split']['train'][0]
    js=[j for j in plan['jobs'] if j['split']=='train' and j['seeds'][0]==seed]
    assert len(js)==2 and [j['color'] for j in js]==[0,2]
    meta=json.loads(Path('cache/v052p/metadata.json').read_text())
    assert seed in meta['summary']['train']['seeds']
    u=[prepare(j) for j in js]
    OUT.mkdir(exist_ok=True)
    def render(q):
        im=Image.new('RGB',(1664,874),NAVY)
        d=ImageDraw.Draw(im)
        def text(x,y,s,n=24,color=WHITE,anchor='lm'):
            d.text((x,y),s,font=font(n),fill=color,anchor=anchor)
        text(24,42,'成对示范    /    同一布局，分别要求先抓红块和先抓绿块',35)
        text(1635,43,f'训练布局 {seed}    ·    第 {q*5} 步',26,GREEN,'rm')
        for i,(folder,gap,h,jaw) in enumerate(u):
            x=22+i*826
            pic=Image.open(folder/f'0_{q:03}_0.jpg').convert('RGB').resize((794,447),Image.Resampling.LANCZOS)
            im.paste(pic,(x,88))
            d.rectangle((x,88,x+162,137),fill=('#a02d37','#02694e')[i])
            text(x+81,113,['先抓红块','先抓绿块'][i],25,WHITE,'mm')
            if q>0:
                lift=h[q*5-1]
                if abs(lift)<.5:lift=0.
                text(x+3,570,f'目标距离 {gap[q*5-1]:.0f} mm      抬高 {lift:.0f} mm      夹爪开度 {jaw[q*5-1]:.2f}',25)
            else:text(x+3,570,'复位，尚未开始运动',25)
            d.rectangle((x,614,x+794,767),fill='#0a1e31')
            d.rectangle((x+454,614,x+538,767),fill='#304858')
            text(x+15,635,'目标高度变化 / mm',19,DIM)
            for z in (0,20,40,60):
                y=752-z*1.65
                d.line((x+14,y,x+778,y),fill='#40607a',width=1)
                text(x+769,y-10,str(z),16,DIM,'rm')
            if q>0:
                pts=[(x+15+t*5.54,752-1.65*max(-6,h[t])) for t in range(5*q)]
                d.line(pts,fill=GREEN,width=4)
                a,b=pts[-1]
                d.ellipse((a-6,b-6,a+6,b+6),fill=WHITE)
        text(24,808,'官方 sort_blocks 仿真    ·    几何控制器示范    ·    同一右臂    ·    每 5 步记录一次前视图    ·    阴影为预定闭爪阶段',22,DIM)
        text(24,846,'曲线使用逐步物理记录，仅供回放和事后核验。画面不是学习模型的执行结果。',20,DIM)
        return im
    render(27).save(OUT/'demonstrations.png')
    dest=OUT/'demonstrations.mp4'
    out=ff.write_frames(str(dest),(1664,874),fps=6,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',
            macro_block_size=2,quality=8,output_params=['-threads','2','-movflags','+faststart'])
    out.send(None)
    try:
        for q in range(40):out.send(render(min(27,q)).tobytes())
    finally:out.close()
    assert ff.count_frames_and_secs(str(dest))[0]==40
    print('DEMO',seed,dest)
if __name__=='__main__':main()
