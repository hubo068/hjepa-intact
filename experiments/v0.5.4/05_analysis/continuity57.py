"""All strict passes in three that fail the extra continuous-elevation check."""
from pathlib import Path
import csv
import numpy as np
from measure57 import _tcp,xyz,COL
from report57 import plan,audit,read,D,OUT

def cases():
    for n,(j,panel) in plan()[0].items():
        if panel!='three':continue
        cfg=read(D/n/'config.json')
        data=audit(n,j,panel)[0]
        with np.load(D/n/'state.npz') as x:
            for r in data:
                if not (r['pass_all'] and not r['pass_continuous']):continue
                i=r['slot']
                for p in r['pieces']:
                    if p['uninterrupted']:continue
                    c=p['c'];k=7*p['a'];sl=slice(k,k+7)
                    h=(j['policy']['start'][c]+4)*5+115
                    center=xyz(x['objects'][:,i,cfg['objects'].index(COL[c]+'_brick')],.02)
                    tip=_tcp(x['arm'][:,i,sl])
                    cmd=_tcp(x['commands'][:,i,sl])
                    span=slice(h-45,h+45)
                    lines=1000*np.stack([center[span,2]-center[19,2],tip[span,2]-center[19,2],
                      cmd[span,2]-center[19,2],np.linalg.norm(tip[span]-center[span],axis=1)],axis=1)
                    yield (n,r['seed'],r['method'],i,c,h,lines)

def main():
    items=sorted(cases(),key=lambda z:z[1])
    OUT.mkdir(exist_ok=True)
    with (OUT/'continuity.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('run seed method slot color step offset block_mm tip_mm command_mm gap_mm'.split())
        for n,s,m,i,c,h,arr in items:
            for t,row in enumerate(arr):w.writerow([n,s,m,i,COL[c],h-44+t,t-44,*row])
    H=220+((len(items)+1)//2)*340
    doc=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1480 {H}" width="1480" height="{H}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
         f'<rect width="1480" height="{H}" fill="#f1f5f8"/>']
    def txt(x,y,s,px=18,ink='#1a354b',b=400,anchor='start'):
        doc.append(f'<text x="{x}" y="{y}" font-size="{px}" fill="{ink}" text-anchor="{anchor}" font-weight="{b}">{s}</text>')
    def line(x,y,u,v,col,w=1,dash=''):
        doc.append(f'<path d="M{x} {y} L{u} {v}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    txt(38,48,'三色分拣通过后再查连续抬高',33,b=700)
    txt(38,85,'显示主判据通过，但从拾取末 15 步到搬运 45 步未能连续合格的全部积木。横轴 0 为拾取末步，纵轴相对该块第 20 步中心高度。',20)
    for x,col,name in [(44,'#097b68','积木中心'),(275,'#305ca8','实测夹持点'),(517,'#bd591a','下发夹持点命令'),(827,'#9f3845','20 毫米门槛')]:
        line(x,122,x+38,122,col,4,'6 5' if x>500 else '')
        txt(x+52,129,name,19)
    txt(1440,129,'浅色区域为追加检查的 60 个控制步',18,'#52697d',anchor='end')
    for b,(n,seed,method,i,c,h,z) in enumerate(items):
        left=32+718*(b%2);top=152+340*(b//2)
        doc.append(f'<rect x="{left}" y="{top}" width="696" height="320" fill="white" rx="8"/>')
        txt(left+19,top+36,f'{seed}   ·   '+('混合' if method=='mix' else '几何')+'组   ·   '+'红黄绿'[c]+'块',21,b=700)
        count=int((z[30:,0]<20).sum())
        txt(left+676,top+36,'低于门槛 %d 步    最大手物间距 %.1f mm'%(count,z[30:,3].max()),17,'#6b4051',anchor='end')
        def X(t):return round(left+65+(t+44)*598/89,2)
        def Y(mm):return round(top+66+(80-mm)*2.0,2)
        assert z[:,:3].min()>=-24 and z[:,:3].max()<=84
        doc.append(f'<rect x="{X(-14)}" y="{Y(80)}" width="{X(45)-X(-14)}" height="200" fill="#e9f4fa"/>')
        for mm in (-20,0,20,40,60,80):
            line(X(-44),Y(mm),X(45),Y(mm),'#9f3845' if mm==20 else '#cedae4',1.3,'4 4' if mm==20 else '')
            txt(left+54,Y(mm)+6,str(mm),16,'#52697d',anchor='end')
        line(X(0),Y(-20),X(0),Y(80),'#536b7d',1.5,'4 4')
        for t in (-40,-25,-14,0,15,30,45):txt(X(t),top+290,str(t),16,'#52697d',anchor='middle')
        for j,col in [(2,'#bd591a'),(1,'#305ca8'),(0,'#097b68')]:
            pts=' '.join(f'{X(t-44)},{Y(v)}' for t,v in enumerate(z[:,j]))
            doc.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{3.6 if j==0 else 2.4}" stroke-dasharray="{"7 4" if j==2 else "none"}" stroke-linejoin="round"/>')
    txt(38,H-26,'单位为毫米。手物距离始终较小也可能伴随明显降手。命令曲线取自限幅后的动作，不能据此单独确定 Actor、反馈或物理接触的因果作用。',18)
    doc.append('</svg>')
    with (OUT/'continuity.svg').open('x') as f:f.write('\n'.join(doc))
    print([s for n,s,*tail in items])
if __name__=='__main__':main()
