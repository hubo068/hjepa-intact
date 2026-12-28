"""Separate exploratory comparisons with no learned motion generator.
Compare the locked full panel to two training-set relative references."""
from pathlib import Path
import numpy as np,json
from collections import defaultdict
from audit53 import score_job,prepare_groups,load,paired,settled,summarize,response,csv_table
from study51 import digest
from space53 import decode
from score51 import _tcp
root=Path('runs/v052p_report')
def main():
    refs=load('logs/v052p_ref_start.json')
    primary=load('logs/v052p_plan.json')
    assert digest('logs/v052p_plan.json')==refs['original'] and refs['split']==primary['split']
    path='weights/v052p/reference.npz'
    assert digest(path)==refs['sha']
    d=dict(np.load(path,allow_pickle=False))
    assert set(d['seed'])==set(load('cache/v052p/metadata.json')['summary']['train']['seeds'])
    starts=defaultdict(list)
    rows=[]
    for job in refs['jobs']+[j for j in primary['jobs'] if j['label']=='Full']:
        loc=Path('runs')/job['name']
        for r,p in score_job(job):
            rows.append(r)
            starts[r['seed']].append(p)
        if job['label']=='Full':continue
        assert load(loc/'config.json')['weights']==refs['sha']
        for z in map(json.loads,(loc/'trace.jsonl').open()):
            if z['q']<4 or 'target' not in z:continue
            q=z['q']-4
            tgt=np.asarray(z['target'])
            if job['label']=='Nearest':
                use=np.flatnonzero(d['color']==job['color'])
                idx=use[np.linalg.norm(d['target'][use,:2]-tgt[:2],axis=1).argmin()]
                code=d['trajectories'][idx,q]
            else:code=d['mean'][q]
            np.testing.assert_array_equal(code,z['raw'])
            np.testing.assert_allclose(decode(code,tgt),np.array(z['requested'])[:,7:],atol=1e-7,rtol=0)
    ids,groups=prepare_groups(rows)
    assert len(ids)==20 and len(rows)==120
    ss=settled(starts)
    report=dict(summary={},effects={},settled=ss,n_matched=sum(s['matched'] for s in ss))
    for label,g in groups.items():
        pairs=[response(label,s,g[s,0],g[s,2]) for s in ids]
        v=summarize(list(g.values()),pairs)
        report['summary'][label]=v
        print(label,v['wins'],v['both'],v['final'],v['wrong'],round(v['end_mm'],2),flush=True)
        if label!='Full':
            report['effects']['Full-'+label]=paired(*({k:t['success'] for k,t in groups[name].items()}
                  for name in ('Full',label)))
    csv_table(root/'reference.csv',[r for r in rows if r['label']!='Full'])
    (root/'reference.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    print('paired with Full',report['n_matched'],report['effects'])
if __name__=='__main__':main()
