"""Post-hoc radii, actual locked executions only. Does not change retry decisions."""
from pathlib import Path
import numpy as np,json
from score51 import _tcp
from collections import defaultdict
from audit54 import save_rows,load
def experiment(jobs):
    rows=[]
    for j in jobs:
        if j['split']!='test':continue
        loc=Path('runs')/j['name']
        p=np.load(loc/'centers.npy')
        meas=np.load(loc/'measured.npy')
        for r in load(loc/'results.json'):
            i,c=r['i'],r['color']
            hand=_tcp(meas[:,i,7:])
            h=p[:,i,:,2]*1000-1000*p[19,i,:,2]
            gap=np.linalg.norm(p[:,i]-hand[:,None,:],axis=2)*1000
            att=r['attempts'][-1]
            a,b=att['start']*5,att['end']*5
            record=dict(seed=r['seed'],color=c,method=j['label'],case=r['case'],attempt=len(r['attempts']),
                first_truth=r['attempts'][0]['truth'],final_truth=att['truth'],pred=att['pred'],
                last_z_mm=float(h[b-1,c]),tail_low_mm=float(h[b-25:b,c].min()),
                tail_max_gap_mm=float(gap[b-25:b,c].max()),tail_min_gap_mm=float(gap[b-25:b,c].min()),
                median_follow_gap=float(np.median(gap[b-25:b,c])),
                height_only=bool((h[b-25:b,c]>=19.99999).all()))
            for radius in [30,35,40,45,50]:
                ok=(h[a:b]>=19.99999)&(gap[a:b]<=radius+.00001)
                conflict=any(np.convolve(ok[:,k].astype(int),np.ones(15),'valid').max()>=15 for k in range(3) if k!=c)
                record['r'+str(radius)]=bool(ok[-25:,c].all() and not conflict)
            assert record['r40']==att['ok']
            rows.append(record)
    return rows
def summarize(rows):
    g=defaultdict(list)
    for r in rows:g[r['method']].append(r)
    return {k:{x:sum(t[x] for t in group) for x in ['r30','r35','r40','r45','r50','height_only']} for k,group in g.items()}
def main(dest):
    jobs=load('logs/v053_plan.json')['jobs']+load('logs/v53aux_plan.json')['jobs']
    rows=experiment(jobs)
    save_rows(dest/'sensitivity.csv',rows)
    (dest/'sensitivity.json').write_text(json.dumps(summarize(rows),indent=1,allow_nan=False))
if __name__=='__main__':
    rows=experiment(load('logs/v053_plan.json')['jobs'])
    print(summarize(rows))
    for row in rows:
        if row['r30']!=row['r50'] or row['r40']!=row['height_only']:print(row)
