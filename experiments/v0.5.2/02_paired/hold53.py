"""Post-hoc check through physical step 140, plus exact inference provenance."""
from pathlib import Path
import numpy as np, json
from collections import Counter,defaultdict
from score51 import _tcp
from audit53 import load,csv_table,settled
from study51 import digest
from space53 import tools,decode
from features53 import acquire

ROOT=Path('runs/v052p_report')
def summarize(rows):
    return dict(n=len(rows),**{k:sum(int(v[k]) for v in rows) for k in
        ('success','last135','held140','continuous','stable_other','wrong','early','gate_edits','packets')},
        **{k:float(np.median([v[k] for v in rows if v[k] is not None])) if any(v[k] is not None for v in rows) else None
           for k in ('det_error_mm','spacing_mm','xy80','height140','gap140','tail_gap_mm','tail_jaw_range')})
def main():
    panel=load('logs/v052p_plan.json')
    audit=load(ROOT/'scores.json')
    scores={(r['label'],r['seed'],r['color']):r for r in audit['rows']}
    starts=defaultdict(list)
    rows=[]
    trained=load('logs/v052p_trained.json')
    assert trained['run_sha']==digest('runs/v052p_fit/summary.json')
    for k,sha in trained['weights'].items():assert sha==digest('weights/v052p/'+k+'.pt')
    for j in panel['jobs']:
        if j['split']!='test':continue
        label=j['label']
        learned=label not in ('Geo','Old')
        root=Path('runs')/j['name']
        cfg=load(root/'config.json')
        if learned:
            g='Full' if label in ('Guard','Swap') else label
            assert cfg['weights']==trained['weights'][g+'_601']
            for k in ('net53.py','trial53.py','space53.py','worker53.py','features53.py'):
                assert digest(Path('src')/k)==cfg['hashes'][k]
        elif label=='Old':
            assert cfg['weights']==digest('weights/v052_fit/T3_601.pt')
        centers=np.load(root/'centers.npy')
        state=np.load(root/'measured.npy')
        logs=defaultdict(list)
        for rec in map(json.loads,(root/'trace.jsonl').open()):logs[rec['i']].append(rec)
        for i,s in enumerate(j['seeds']):
            c=j['color']
            r=scores[label,s,c]
            use=2-c if label=='Swap' else c
            seq=logs[i]
            req=acquire([np.asarray(f['det']) for f in seq[:5]],use)
            err=None if req is None else float(np.linalg.norm(req-centers[19,i,use])*1000)
            n=edits=0
            if learned:
                for f in seq[4:]:
                    if req is None:assert 'raw' not in f;continue
                    assert f['color']==use and f['requested_color']==c
                    assert f['x'][116+use]==1.
                    assert np.array_equal(f['target'],req)
                    act=decode(np.array(f['raw']),req,g=='Abs')
                    before=np.array(f['pre_guard'])
                    assert np.allclose(before[:,7:],act,atol=1e-7,rtol=0.)
                    edited=abs(before-np.array(f['requested']))>1e-6
                    assert not edited[:,:13].any()
                    assert (not edited.any()) or label=='Guard'
                    assert int(edited.sum())==f.get('guarded',0)
                    edits+=int(edited.sum())
                    n+=1
            pts=centers[:,i,c]
            hand=_tcp(state[:,i,7:])
            gap=np.linalg.norm(hand-pts,axis=1)
            high=pts[:,2]-pts[19,2]
            flags=(high>=.020-1e-8)&(gap<=.040+1e-8)
            passed=bool(r['success'])
            keep=bool(passed and flags[-25:].all())
            other=r['per_color'][('red','yellow','green')[2-c]]
            row=dict(label=label,seed=s,color=c,used=use,packets=n,gate_edits=edits,
                success=passed,wrong=r['wrong'],last135=bool(passed and r['held_at_last']),
                held140=bool(passed and flags[-1]),continuous=keep,
                stable_other=bool(other['stable'] and sum(a['stable'] for a in r['per_color'].values())==1),
                early=r['early'],spacing_mm=float(np.linalg.norm(centers[19,i,0,:2]-centers[19,i,2,:2])*1000),
                det_error_mm=err,xy80=float(np.linalg.norm(hand[79,:2]-pts[19,:2])*1000),
                height140=float(high[-1]*1000),gap140=float(gap[-1]*1000),
                tail_gap_mm=float(gap[-25:].max()*1000),tail_jaw_range=float(np.ptp(state[-25:,i,13])))
            rows.append(row)
    assert len(rows)==400
    csv_table(ROOT/'hold.csv',rows)
    report={g:summarize([r for r in rows if r['label']==g]) for g in audit['summary']}
    (ROOT/'hold.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    for g,a in report.items():print(g,'final 135/140/25 steps',a['last135'],a['held140'],a['continuous'],'opposite',a['stable_other'],'gate steps',a['gate_edits'])
if __name__=='__main__':main()
