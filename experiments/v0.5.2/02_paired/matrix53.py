"""Read-only figure from the three V052 supplementary review tables."""
import csv,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def grid(rows,groups):
    table={}
    for r in rows:
        if r['label'] not in groups:continue
        key=int(r['seed']),r['label'],int(r['color'])
        assert r['success'] in ['True','False'] and r['continuous'] in ['True','False']
        value=int(r['success']=='True')+int(r['continuous']=='True')
        assert value!=1 or r['success']=='True'
        if key in table:
            assert key[1]=='Full' and table[key]==value
        table[key]=value
    seeds=sorted({s for s,g,c in table})
    assert len(seeds)==20 and set(table)=={(s,g,c) for s in seeds for g in groups for c in [0,2]}
    return seeds,table

@lru_cache(None)
def font(n,bold=False):
    path=Path('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc')
    if not path.exists():path=Path('/usr/share/fonts/wqy-microhei/wqy-microhei.ttc')
    return ImageFont.truetype(str(path),2*n)
def main(base):
    root=Path(base)/'runs'
    diag=root/'v052p_diagnostics'
    primary=read(root/'v052p_report/hold.csv')+read(diag/'tailref.csv')
    orig=read(root/'v052far_report/regression.csv')
    far=read(root/'v052far_report/challenge.csv')
    im=Image.new('RGB',(3600,2720),'#f1f5f8')
    d=ImageDraw.Draw(im)
    ink='#18364c'
    teal='#007566'
    warm='#c55a17'
    slate='#556983'
    def txt(x,y,s,n=23,co=ink,b=False,a='lm'):
        d.text((2*x,2*y),s,fill=co,font=font(n,b),anchor=a)
    def bar(x,y,w,h,c):
        d.rectangle([x*2,y*2,x*2+w*2,2*y+2*h],fill=c)
    def marker(x,y,val):
        if val==2:d.ellipse((2*x-16,2*y-16,2*x+16,2*y+16),fill=teal)
        if val==1:d.polygon([(x*2-20,y*2),(x*2,2*y-20),(x*2+20,y*2),(x*2,2*y+20)],fill=warm)
        if val==0:
            for k in (-1,1):d.line([2*x-12,2*y-12*k,2*x+12,2*y+12*k],fill=slate,width=7)
    txt(41,58,'同一布局换目标后，还能抓对并保持吗？',41,b=True)
    txt(1750,58,'V0.5.2    /    右臂首抓    /    逐布局复核',26,slate,a='rm')
    for x,v,label in [(54,2,'稳定抓对，且末 25 步连续持有'),(515,1,'稳定抓对，末段未全程持有'),(930,0,'未达到稳定抓对标准')]:
        marker(x,132,v)
        txt(x+23,132,label,24)
    txt(1750,132,'每格左侧为抓红，右侧为抓绿',23,ink,True,'rm')
    shared=['Full','Head','Random','BC','Hold']
    for j,(rows,names,title) in enumerate([(primary+orig,shared+['Mean'],'原 20 个布局  /  包含模板与事后保持复测'),(far,shared,'另 20 个新布局  /  至少一个目标靠近臂展边界')]):
        sids,table=grid(rows,names)
        left=39+j*872
        bar(left,186,850,1051,'white')
        bar(left,186,850,70,ink)
        txt(left+22,220,title,26,'#ffffff',True)
        width=675/len(names)
        txt(left+22,309,'布局编号',22,slate)
        for a,name in enumerate(names):
            x=left+159+(a+.5)*width
            txt(x,288,name,23,ink,True,'mm')
            txt(x,326,'红   绿',19,slate,False,'mm')
        for k,s in enumerate(sids):
            y=368+k*39
            if k%2==0:bar(left,y-19,850,38,'#f2f6fa')
            txt(left+22,y,str(s),22,ink)
            for a,name in enumerate(names):
                for c in (0,2):
                    x=left+159+(a+.5)*width+(c-1)*18
                    marker(x,y,table[s,name,c])
        for y,threshold,caption in [(1156,1,'稳定抓对'),(1208,2,'全程保持')]:
            bar(left,y-24,850,48,'#e4f0ef' if threshold==2 else '#e6ecf3')
            txt(left+22,y,caption,22,ink,True)
            for a,name in enumerate(names):
                total=sum(v>=threshold for (_,g,_),v in table.items() if g==name)
                txt(left+159+(a+.5)*width,y,f'{total}/40',23,teal if threshold==2 else ink,True,'mm')
    txt(41,1276,'Full 联合微调     Head 冻结 Actor     Random 随机初始化 Actor     BC 直接回归     Hold 在 Full 上固定检查期姿态     Mean 平均模板',23)
    txt(41,1321,'稳定抓对要求目标连续抬高并靠近夹持点至少 15 步。全程保持另要求第 116–140 步均满足条件。两列的布局编号不同，按各自组内配对。',22,slate)
    im.resize((1800,1360),Image.Resampling.LANCZOS).save(diag/'matrix.png')
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'results')
