"""Assemble annotated replays of the three real simulation cameras, at six policy packets/s."""
from pathlib import Path
import sys,json
import cv2, numpy as np, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from audit_cross43 import read

FONT='/usr/share/fonts/wqy-microhei/wqy-microhei.ttc'
F={size:ImageFont.truetype(FONT,size) for size in (16,18,20,22,24,26,28,32)}
STAGE=dict(settle='等待物块落稳',approach='接近',descend='下降',align='对准',close='闭合',squeeze='夹紧',
        lift='提起',check='核实抓取',carry='搬运',lower='降低高度',pause='等待稳定',open='松爪',
        free='释放',clear='抬手',retreat='撤臂',back='撤回',reopen='重新张开',observe='重新定位',
        abort='退出',finished='动作结束')
LEGS=dict(red='红块',green='绿块',handoff='黄块 · 送往中转点',receive='黄块 · 左臂接取',yellow='黄块 · 倾斜抓取')
def main(dest,folders):
    writer=imageio_ffmpeg.write_frames(str(dest),(1248,704),fps=6,codec='libx264',pix_fmt_in='rgb24',
                quality=8,macro_block_size=2,output_params=['-threads','2','-movflags','+faststart'])
    writer.send(None)
    try:
        for j,folder in enumerate(folders):
            rows=read(folder)
            out=json.loads((folder/'result.json').read_text())
            title={'tilt':'倾斜直抓','relay':'双臂中转','fastrelay':'双臂中转 · 缩短动作时长','boundedrelay':'双臂中转 · 控制步幅',
                   'fastmiss':'抓空后重新定位与重抓','miss':'抓空后重新定位与重抓'}[out['mode']]
            label={'geometry':'几何控制','endpoint':'末点插值','intact':'INTACT 五步修正'}[out['method']]
            note='等待定位'
            for i,r in enumerate(rows):
                im=Image.new('RGB',(1248,704),'#101e29')
                d=ImageDraw.Draw(im)
                def txt(x,y,s,sz=20,col='#f2f7f6'):
                    d.text((x,y),s,font=F[sz],fill=col)
                txt(20,10,f'{j+1:02}   {title}',28)
                txt(632,17,'ManipArena   /   sort_blocks    ·    布局 43    /    '+label,20,'#add8d4')
                for k,(x,y,w,h) in enumerate([(18,64,896,504),(926,64,304,228),(926,340,304,228)]):
                    rgb=cv2.imread(str(folder/f'q{i:03}_{k}.jpg'))[:,:,::-1]
                    im.paste(Image.fromarray(cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)),(x,y))
                txt(934,302,'左腕',18)
                txt(1150,575,'右腕',18)
                for e in r['events']:
                    if e['kind']=='plan':note='测试偏移 80 毫米' if e['inject'] else ('重新定位后第 2 次尝试' if e['attempt']==2 else '已定位')
                    if e['kind']=='grasp':
                        note={'loaded':'检测到夹持','empty':'检出抓空，撤回重试','uncertain':'夹持不确定','wrong_color':'颜色不符'}[e['verdict']]
                    if e['kind']=='released':note='已松爪'
                arm='右臂' if r['arm'] else '左臂'
                txt(20,584,f'{arm}    {LEGS.get(r["leg"],"初始化")}    /    {STAGE.get(r["stage"],r["stage"])}',24)
                txt(627,585,note,22,'#ffd991')
                txt(932,596,f'{i*5:03} 步    {i*5/30:05.2f} 秒',20,'#bbd2e1')
                d.rectangle([20,636,1228,641],fill='#405260')
                d.rectangle([20,636,20+round(1208*i*5/600),641],fill='#72e1c8')
                txt(20,657,'仿真观测  ·  每 5 步采样一组画面  ·  30 步 / 秒',18,'#aec3d0')
                if i==len(rows)-1:
                    msg='满足三色对位条件' if out['success'] else '未完成全部对位'
                    txt(700,654,f'环境结果    {out["steps"]} 步    {msg}',22,'#72e1c8' if out['success'] else '#ffd991')
                writer.send(im.tobytes())
            for _ in range(9):writer.send(im.tobytes())
    finally:
        writer.close()
    print(dest,dest.stat().st_size)

if __name__=='__main__': main(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
