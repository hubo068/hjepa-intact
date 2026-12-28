"""Secondary dense physical retention on the two non-neural references."""
from pathlib import Path
import numpy as np
from audit53 import load,score_job,csv_table
from score51 import _tcp

def main():
    plan=load('logs/v052p_ref_start.json')
    out=Path('runs/v052p_diagnostics')
    out.mkdir(exist_ok=True)
    rows=[]
    for j in plan['jobs']:
        d=Path('runs')/j['name']
        m=np.load(d/'measured.npy')
        c=np.load(d/'centers.npy')
        for r,_ in score_job(j):
            i=r['i']
            p=c[:,i,r['color']]
            gap=np.linalg.norm(_tcp(m[:,i,7:])-p,axis=1)
            mask=(gap<=.04000001)&(p[:,2]-p[19,2]>=.01999999)
            assert r['final']==bool(r['success'] and mask[134])
            rows.append(dict(label=r['label'],seed=r['seed'],color=r['color'],success=r['success'],
                        last135=r['final'],held140=bool(r['success'] and mask[-1]),
                        continuous=bool(r['success'] and mask[-25:].all())))
    stats=load('runs/v052p_report/reference.json')
    for name in ('Mean','Nearest'):
        vals=[r for r in rows if r['label']==name]
        assert len(vals)==40 and sum(r['success'] for r in vals)==stats['summary'][name]['wins']
        print(name,*(sum(r[k] for r in vals) for k in ('success','last135','held140','continuous')))
    csv_table(out/'tailref.csv',rows)
if __name__=='__main__':main()
