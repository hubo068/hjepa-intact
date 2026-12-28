"""Follow physical traces of unforced loss. Read-only input from primary test batches."""
import csv,json
from pathlib import Path
import numpy as np
from score51 import _tcp
from audit54 import save_rows,load
from extra54 import longcheck
from report54 import Canvas,TEAL,BLUE,RUST,NAVY,INK,MUTED

def extract(j):
    root=Path('runs')/j['name']
    meas=np.load(root/'measured.npy')
    brick=np.load(root/'centers.npy')
    seq=[[] for _ in range(10)]
    for r in map(json.loads,(root/'trace.jsonl').open()):seq[r['i']].append(r)
    results=load(root/'results.json')
    for d in longcheck(j):
        i=j['seeds'].index(d['seed'])
        att=results[i]['attempts'][d['attempt']-1]
        a,b,c=att['start'],att['end'],d['color']
        p=brick[:,i,c]
        m=meas[:,i,7:]
        tip=_tcp(m)
        gap=np.linalg.norm(p-tip,axis=1)*1000
        rise=(p[:,2]-p[19,2])*1000
        live=(gap<=40.00001)&(rise>=19.99999)
        q=a+j['A']+4
        last=seq[i][q-1]
        pos=p[5*q-1,:2]
        def error(key):
            coord=key if type(key)!=str else last.get(key)
            return round(float(np.linalg.norm(np.asarray(coord)[:2]-pos)*1000),4) if coord is not None else None
        def last_summary():
            hand=tip[5*a:5*b]
            a1=live[5*a:5*b]
            v=np.flatnonzero(a1)
            if not len(v):return {}
            first=v[0]
            series=hand[first:]
            t=5*a+first
            on=np.flatnonzero(np.diff(np.r_[False,a1,False].astype(int)))
            longest=int((on[1::2]-on[::2]).max())
            return dict(held_steps=longest,peak_mm=float(rise[t:5*b].max()),hand_excursion_mm=float(np.linalg.norm(series-series[0],axis=1).max()*1000),
                  jaw_range=float(np.ptp(m[t:5*b,6])),first_evidence=int(t)+1,last_evidence=5*a+v[-1].item()+1)
        d.update(vision_mm=error(last.get('input',{}).get('target')),origin_mm=error('origin'),
                 free_mm=error('unclipped_origin'),step_end=5*b,**last_summary())
        yield d

def draw_verify():
    tab=load('runs/v053_verifier/summary.json')
    extra=load('runs/v053_report/extra.json')
    full=load('runs/v053_report/scores.json')
    D=Canvas('独立验证器能分清哪些情况？','旧布局按整布局四折验证。新布局四组共 160 次首抓，共享布局，按事件描述，不按 160 个独立布局推断。',1020)
    m1,m2=tab['robot_oof'],tab['oof']
    D.text(44,188,'历史开发数据   /   四类召回率',29,NAVY)
    classes=['held','miss','descent','slip']
    names=['仍持有','抓空','手部下降','疑似滑落']
    for x,title in [(45,'真值'),(257,'仅手位与开度'),(926,'加入前视与腕部视觉')]:D.text(x,251,title,25)
    for i,k in enumerate(classes):
        y=310+72*i
        D.rect(32,y-32,1748,y+32,'#ffffff')
        D.text(46,y,names[i],25,INK)
        for x,m,color in [(256,m1,BLUE),(927,m2,TEAL)]:
            n=m['counts'][k]
            a=m['confusion'][i][i]
            D.bar(x,y,a,n,color,360)
            D.text(x+495,y,f'{100*a/n:.1f}%',25,color)
    D.text(44,613,'独立新布局   /   适配后首抓末步分类',29,NAVY)
    s=extra['attempt1']['new']
    for x,h in zip((48,340,607,874,1141,1420),['真值  /  预测',*names,'合计判对']):D.text(x,673,h,23,MUTED)
    for i,(name,row) in enumerate(zip(names,s['confusion'])):
        y=720+i*53
        D.rect(32,y-23,1748,y+23,'#ffffff')
        D.text(48,y,name,23)
        for k,v in enumerate(row):D.text(340+267*k,y,str(v),25,TEAL if i==k else RUST if v else INK)
        D.text(1420,y,f'{row[i]}/{sum(row)}' if sum(row) else '无样本',24)
    D.text(44,961,'下半部分包含人为张爪。分类指末步状态，抓取成绩还要检查最后 25 个物理步。',24,MUTED)
    return D.output()
def main():
    out=Path('runs/v53aux_report')
    out.mkdir(exist_ok=True)
    plans=load('logs/v053_plan.json')['jobs']+load('logs/v53aux_plan.json')['jobs']
    rows=[r for j in plans if j['split']=='test' for r in extract(j)]
    save_rows(out/'alignment.csv',rows)
    summary={}
    for group in ('Full','Head','Mean','BC','Direct'):
        rr=[r for r in rows if r['method']==group]
        gl={}
        for name in ['clean','early','late','release','retry']:
            sub=[r for r in rr if (r['attempt']==2 if name=='retry' else r['case']==name and r['attempt']==1)]
            def med(k):
                values=[v[k] for v in sub if v[k]!=None]
                return round(float(np.median(values)),3) if values else None
            gl[name]=dict(n=len(sub),**{k:med(k) for k in ('vision_mm','origin_mm','free_mm','align_xy_mm')})
        gl['unforced_loss']=[r for r in rr if r['unforced_loss']]
        summary[group]=gl
    draw_verify().save(out/'verifier.png')
    (out/'alignment.json').write_text(json.dumps(summary,indent=1,allow_nan=False))
if __name__=='__main__':main()
