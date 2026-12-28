"""Worked example. First strict carry loss in the ordered Joint challenge runs."""
from pathlib import Path
import numpy as np, json
from PIL import Image
from report54 import Canvas,NAVY,BLUE,TEAL,MUTED,INK,RUST
from score51 import _tcp
from audit54 import save_rows
from study51 import save,digest

out=Path('runs/v53c_report')
def main():
    out.mkdir(exist_ok=True)
    seed=15032652
    f=Path('runs/v53c_Joint_601_7')
    i=2
    rec=json.loads((f/'results.json').read_text())[i]
    assert rec['seed']==seed and rec['action']=='search' and rec['attempts'][0]['truth']=='slip'
    assert rec['attempts'][1]['ok']
    s=np.load(f/'measured.npy')[:,i,7:]
    hand=_tcp(s)
    xyz=np.load(f/'centers.npy')[:,i,rec['color']]
    ht=(hand[:,2]-xyz[19,2])*1000
    bt=(xyz[:,2]-xyz[19,2])*1000
    gap=np.linalg.norm(hand-xyz,axis=1)*1000
    steps=np.arange(1,len(s)+1)
    rows=[dict(step=int(t),hand_mm=h,block_mm=b,gap_mm=g,opening=o) for t,h,b,g,o in zip(steps,ht,bt,gap,s[:,6])]
    save_rows(out/'example.csv',rows)
    t=Canvas('绿块滑落之后，模型选择扩大搜索并重抓','布局 15032652  /  完整组  /  训练种子 601  /  35 步接近  /  首抓闭合下限为 2.29  /  右臂',1120)
    pictures={}
    for a,(q,caption) in enumerate([(27,'首抓搬运前'),(37,'手物分离'),(48,'退回再观察'),(84,'重抓搬运完成')]):
        p=f/f'{i}_{q:03}_0.jpg'
        pictures[str(p)]=digest(p)
        x=38+a*430
        t.rect(x,168,x+410,620,'white')
        t.text(x+14,202,caption,27,NAVY)
        t.text(x+396,202,f'第 {5*q} 步',22,MUTED,'rm')
        im=Image.open(p).convert('RGB')
        w,h=im.size
        # Constant frontal framing around the mid-table region, identical across the four panels.
        img=im.crop((int(.29*w),int(.23*h),int(.78*w),int(.83*h))).resize((820,564),Image.Resampling.LANCZOS)
        t.im.paste(img,(2*x,452))
        for j,(k,v) in enumerate([('积木高度',bt),('手物距离',gap)]):
            t.text(x+14,541+j*48,k,22,MUTED)
            t.text(x+391,541+j*48,f'{v[q*5-1]:.1f}  毫米',24,TEAL if j==0 else INK,'rm')
    t.text(45,675,'夹持点与积木的高度变化',29,NAVY)
    for x,name,col in [(1060,'夹持点高度',BLUE),(1310,'积木高度',TEAL)]:
        t.rect(x,670,x+42,676,col)
        t.text(x+55,673,name,23,INK)
    t.text(1730,673,'单位为毫米',21,MUTED,'rm')
    x=lambda n:116+(n-20)*4.02
    y=lambda n:994-n*1.22
    t.rect(116,724,1724,1010,'white')
    for ix in (185,420):
        t.rect(x(ix-25),724,x(ix),1010,'#d9eeea')
    for v in [0,50,100,150,200]:
        t.rect(116,y(v),1724,y(v)+1,'#cbd9e3')
        t.text(96,y(v),str(v),20,MUTED,'rm')
    for ix in [20,75,135,185,255,310,370,420]:
        t.text(x(ix),1031,str(ix),20,MUTED,'mm')
    t.rect(x(185)-1,724,x(185)+1,1009,RUST)
    for v,col in ((ht,BLUE),(bt,TEAL)):
        coords=[(int(2*x(int(k))),int(2*y(np.clip(v[k-1],-10,220)))) for k in steps[19:420]]
        t.d.line(coords,fill=col,width=8,joint='curve')
    t.text(x(185)-17,761,'判定分离',22,RUST,'rm')
    t.text(42,1080,'横轴为控制步，浅色区为两次检查的最后 25 步。首抓没有主动张爪。该例来自受控弱夹持，不能代表普通搬运的滑落率。',23,MUTED)
    t.output().save(out/'example.png')
    save(out/'example.json',dict(run=str(f),slot=i,seed=seed,images=pictures,decision=rec['policy'],
        first=rec['attempts'][0]['prob'],second=rec['attempts'][1]['prob']))
if __name__=='__main__':main()
