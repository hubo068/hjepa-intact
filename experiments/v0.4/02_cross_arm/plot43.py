"""A chart of object measurements, separate from controller observations."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
import sys
import numpy as np
from audit_cross43 import read

def plot(dst,folders):
    scale=2
    W,H=1200,796
    im=Image.new('RGB',(W*scale,H*scale),'#fafbf9')
    d=ImageDraw.Draw(im)
    font='/usr/share/fonts/wqy-microhei/wqy-microhei.ttc'
    fs={k:ImageFont.truetype(font,k*scale) for k in (14,15,16,17,18,19,20,22,24,26,32)}
    ink='#173549';muted='#446173';teal='#046d65';yellow='#b37405';red='#c44038'
    def text(x,y,msg,size=17,col=ink,anchor='lm'):
        d.text((x*scale,y*scale),msg,font=fs[size],fill=col,anchor=anchor)
    def line(pts,col='#d7e0e4',width=1):
        d.line([(int(x*scale),int(y*scale)) for x,y in pts],fill=col,width=width*scale,joint='curve')
    def point(x,y,col,r=4):
        d.ellipse([(x-r)*scale,(y-r)*scale,(x+r)*scale,(y+r)*scale],fill=col)
    text(42,43,'布局 43   /   积木是否真的被提起？',32)
    text(42,90,'曲线取自仿真物体的实际位置。每 5 步记录一次，纵轴为相对落稳后桌面的高度（毫米）。',18,muted)
    X=lambda t:224+926*t/600
    for j,(root,k,title,detail,color) in enumerate(zip(folders,['yellow','yellow','red'],['倾斜直抓','双臂中转','抓空后重试'],['左臂 · 黄块','右臂 → 左臂 · 黄块','右臂 · 红块'],[yellow,teal,red])):
        rows=read(root)
        res=json.loads((root/'result.json').read_text())
        bottom=268+191*j
        Y=lambda h:bottom-h*1.45
        text(42,bottom-97,title,24)
        text(42,bottom-59,detail,17,muted)
        text(42,bottom-22,str(res["steps"])+' 步达标' if res['success'] else '超时',18,teal)
        for h in (0,30,60):
            text(211,Y(h),str(h),15,muted,'rm')
            line([(X(0),Y(h)),(X(600),Y(h))])
        for t in range(0,601,100):
            line([(X(t),Y(76)),(X(t),Y(0))],'#e2e8e9')
            if j==2:text(X(t),bottom+26,str(t),16,muted,'mm')
        pts=[]
        for r in rows[4:]:
            h=1000*(r['objects'][k+'_brick'][2]-rows[4]['objects'][k+'_brick'][2])
            pts.append((X(5*r['q']),Y(h)))
        line(pts,color,3)
        for r in rows:
            for e in r['events']:
                if e['kind']!='grasp' or e['color']!=k:continue
                q=r['q']
                x,y=pts[q-4];point(x,y,color,5)
                caption=('抓空 · 0 毫米' if e['verdict']=='empty' else
                         ('右臂提起' if e['leg']=='handoff' else '左臂接取' if e['leg']=='receive' else
                          '重新抓起' if j==2 else '左臂提起'))
                if e['verdict']=='empty':
                    line([(x,y-10),(x,y-48)],color)
                    text(x-6,y-68,caption,17,color,'mm')
                else:
                    text(x-4,bottom-129,caption,17,color,'mm')
        point(*pts[-1],color)
    text(687,710,'仿真步数（30 步 / 秒）',17,ink,'mm')
    text(42,759,'中转时，黄块先落回桌面，再由左臂接取。曲线止于判定前最后一组观测，完全松爪另做物理回放核验。',16,muted)
    im.resize((1800,1194),Image.Resampling.LANCZOS).save(dst,optimize=True)

if __name__=='__main__':plot(Path(sys.argv[1]),[Path(p) for p in sys.argv[2:]])
