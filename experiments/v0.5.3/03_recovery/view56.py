"""Render a local three-action explorer without network requests."""
from pathlib import Path
import json,csv
import numpy as np
from score51 import _tcp
from value56 import ACTIONS
def read(p):return json.loads(p.read_text())
def pack():
    report=Path('runs/v53d_report')
    pairs={(int(x['seed']),int(x['A'])):x for x in csv.DictReader((report/'pairs.csv').open(encoding='utf-8-sig'))}
    panel=[]
    for j in read(Path('logs/v53d_plan.json'))['jobs']:
        if j['stage']!='test':continue
        d=Path('runs')/j['name']
        pos={}
        for k in ('first',)+ACTIONS:
            pre='' if k=='first' else k+'_'
            pos[k]=[np.load(d/(pre+x+'.npy')) for x in ('measured','centers')]
        for i,r in enumerate(read(d/'results.json')):
            a=r['A'];p=pairs[r['seed'],a];f=r['first']
            row=dict(id=r['seed'],a=a,c=r['color'],kind=r['case'],pred=f['pred'],truth=f['truth'],
                ok=f['ok'],raw=p['before']=='True',err=[round(float(p[x+'_mm']),1) for x in ['before','after']],
                run=d.name,i=i,obs=f['prob'],bias=j['bias'][i],grip=j['grip'][i],order=j['order'][:3],
                real=r['branches'],p={k:v for k,v in r['votes'].items() if k in ('INTACT','Obs','Legacy','Fixed')},charts={})
            for k,(m,centers) in pos.items():
                blk=centers[:,i,r['color']]
                h=blk[:,2]-pos['first'][1][19,i,r['color'],2]
                gap=np.linalg.norm(blk-_tcp(m[:,i,7:]),axis=1)
                row['charts'][k]=np.round(np.column_stack((h,gap))*1000,1).tolist()
            panel.append(row)
    assert len(panel)==240
    return panel
if __name__=='__main__':
    t=Path('src/view56.html').read_text(encoding='utf-8')
    panel=pack()
    with Path('runs/v53d_report/viewer.html').open('x',encoding='utf-8') as f:
        f.write(t.replace('__PANEL__',json.dumps(panel,allow_nan=False,separators=(',',':'))))
