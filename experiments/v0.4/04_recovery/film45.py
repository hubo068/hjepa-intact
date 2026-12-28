"""Assemble V0.4 review clips from the actual current-query camera frames."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from video44 import episodes,frames,SIZE
import imageio_ffmpeg
import sys
import numpy as np

def make(name,items):
    output=Path('runs/v045_report')/(name+'.mp4')
    output.parent.mkdir(exist_ok=True)
    fontpath='/usr/share/fonts/wqy-microhei/wqy-microhei.ttc'
    f=ImageFont.truetype(fontpath,27)
    small=ImageFont.truetype(fontpath,20)
    writer=imageio_ffmpeg.write_frames(str(output),SIZE,fps=6,codec='libx264',quality=7,pix_fmt_in='rgb24',
                macro_block_size=2,output_params=['-threads','2','-movflags','+faststart'])
    writer.send(None)
    n=0
    try:
        for t,idx,title in items:
            root=Path('runs')/('v045_'+t)
            result,rows=next(episodes(root,[idx]))
            note='等待画面稳定，定位三块积木和三张色纸'
            for image,row in zip(frames(root,result,rows),rows):
                d=ImageDraw.Draw(image)
                d.rectangle((0,0,980,55),fill='#0c1927')
                d.text((24,15),title,font=f,fill='white',anchor='lt')
                for e in row['events']:
                    k=e['kind']
                    if k=='acquire':note='前视定位完成'
                    if k=='plan':note='规划抓取角度    俯角 %d°    偏航 %d°'%(e['pitch'],e['yaw'])
                    if k=='aligned':note='闭爪前对准偏差 %.2f 毫米'%e['error_mm']
                    if k=='grasp':note='夹持检查    '+e['verdict']
                    if k=='lost_contact':note='检测到失手，撤回并重新定位' if not e.get('tip_risk') else '检测到失手及侧翻风险，准备重新定位'
                    if k=='reacquired':note='已重新定位，开始接取或重抓'
                    if k=='overlap':note='一臂撤回，同时另一臂开始接近'
                    if k=='released':note='已执行放置与松爪'
                    if k=='out_of_reach':note='对准偏差超限，停止闭爪'
                    if k=='secure':note='夹爪反馈偏低，腕部仍看到目标，原位补夹'
                    if k=='fixed_delay':note='固定等待 5 步'
                    if k=='decision':note='恢复头评分 %.3f    %s'%(e['prob'],'停止当前搬运并重新观察' if e['recover'] else '继续当前动作')
                if row['arm']==0:
                    with Image.open(root/f"{idx}_{row['q']:03}_1.jpg") as src:
                        image.paste(src.convert('RGB').resize((424,318),Image.Resampling.LANCZOS),(992,102))
                    d.rectangle((992,102,1148,135),fill='#142736')
                    d.text((1003,109),'左腕相机',font=small,fill='#6bdfd6',anchor='lt')
                d.rectangle((28,699,958,756),fill='#172839')
                d.text((42,708),note,font=f,fill='#ffce86',anchor='lt')
                if 'handoff' in row['leg'] and row['stage']=='carry' and name=='routes':
                    image.save(output.parent/'handoff.png')
                writer.send(image.tobytes())
                n+=1
    finally:writer.close()
    count,duration=imageio_ffmpeg.count_frames_and_secs(str(output))
    assert count==n
    print(output,count,duration)

if __name__=='__main__':
    if sys.argv[1]=='routes':
        make('routes',[('arm',0,'布局 49270   /   右臂换向直抓'),('arm',3,'布局 49270   /   换臂先移开黄块'),('arm',1,'布局 49270   /   左臂放到桌面，右臂重新定位接取')])
    else:
        make(sys.argv[1],[(s.split(',')[0],int(s.split(',')[1]),s.split(',')[2]) for s in sys.argv[2:]])
