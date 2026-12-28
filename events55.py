"""Build train/validation event indexes without mixing in the evaluation panel.
The small arrays are physical annotations. Observations remain linked to the
full sensor history in runs/. No new sample is created for repeated windows.
"""
from pathlib import Path
import json
import numpy as np
from collections import Counter
from score51 import _tcp
from audit54 import save_rows,digest
from study51 import save

def read(p):return json.loads(Path(p).read_text())
def append_curves(records,out):
    by_run={}
    for r in records:by_run.setdefault(r['run'],[]).append(r)
    summary=[]
    for name,rows in by_run.items():
        root=Path('runs')/name
        centers=np.load(root/'centers.npy')
        state=np.load(root/'measured.npy')
        raw=read(root/'results.json')
        for r in rows:
            i,c=r['slot'],r['color']
            rec=raw[i]
            assert rec['seed']==r['seed']
            ref=centers[19,i,c]
            end=rec['attempts'][-1]['end']*5
            steps=np.arange(0,end,1)
            p=centers[:end,i,c]
            m=state[:end,i,7:]
            h=_tcp(m)
            curve=np.column_stack(((p[:,2]-ref[2])*1000,(h[:,2]-ref[2])*1000,
                    np.linalg.norm(h-p,axis=1)*1000,m[:,6],np.linalg.norm(p[:,:2]-ref[:2],axis=1)*1000))
            assert np.isfinite(curve).all()
            summary.append(dict(run=name,slot=i,steps=end,curves=np.round(curve.astype(float),2).tolist()))
    (out/'curves.json').write_text(json.dumps(summary,separators=(',',':'),allow_nan=False))

def index():
    out=Path('cache/v53b')
    report=Path('runs/v53b_dev_report')
    meta=read(report/'scores.json')
    plan=read('logs/v53b_plan.json')
    manifest={}
    labels=meta['attempts']
    assert not set(r['seed'] for r in labels)&set(plan['split']['test'])
    for part in ('train','val'):
        subset=[r for r in labels if r['seed'] in plan['split'][part]]
        cases=[]
        for r in subset:
            if not r['unforced_loss']:continue
            run=r['run'];slot=r['slot']
            root=Path('runs',run)
            start=int(r['start_step'])-1
            end=int(r['end_step'])
            assert r['case']!='low' and r['truth']=='slip'
            c=r['color']
            t=r['separation_step']
            centers=np.load(root/'centers.npy')
            state=np.load(root/'measured.npy')
            s=read(root/'results.json')[slot]
            check=s['attempts'][r['attempt']-1]
            assert start==check['start']*5 and end==check['end']*5
            assert (root/f'{slot}_{(t-1)//5:03}_0.jpg').exists()
            p=centers[start:end,slot,c]
            m=state[start:end,slot]
            h=_tcp(m[:,7:])
            # Labels and physical evidence kept apart from observation arrays.
            fname=f"{part}_{run}_{slot}_{r['attempt']}.npz"
            sub=out/'events'
            sub.mkdir(parents=True,exist_ok=True)
            path=sub/fname
            with path.open('xb') as f:
                np.savez_compressed(f,frames=np.asarray(check['frames'],np.float32),
                    frame_steps=np.arange(start,end+1,5),observed_arm=m,
                    label_tcp=h,label_xyz=p,label_steps=np.arange(start+1,end+1),label_rest=centers[19,slot,c])
            cases.append(dict(split=part,seed=r['seed'],A=r['A'],case=r['case'],color=c,
                run=run,slot=slot,attempt=r['attempt'],source=r['source'],first_step=start+1,
                last_step=end,lost_at=t,strict_drop=r['strict_drop'],max_jaw=r['max_jaw_after_evidence'],
                drop_mm=r['peak_to_end_mm'],pred=r['pred'],truth=r['truth'],
                after=s['action'] if r['attempt']==1 else 'end',final=s['attempts'][-1]['ok'],
                packet_pattern=str(root)+f'/{slot}_{{packet:03}}_{{camera}}.jpg',
                file=str(path),sha256=digest(path)))
        save_rows(report/f'events_{part}.csv',cases)
        manifest[part]=dict(n_attempts=len(subset),first=sum(r['attempt']==1 for r in subset),
            eligible=sum(r['case']!='low' for r in subset),loss=len(cases),layouts=len({r['seed'] for r in cases}),
            strict=sum(r['strict_drop'] for r in cases),strict_layouts=len({r['seed'] for r in cases if r['strict_drop']}),
            sources=dict(Counter(r['source'] for r in cases)),cases=cases)
    save(report/'events.json',manifest)
    print('EVENT BANK',[(k,x['loss'],x['strict']) for k,x in manifest.items()])
if __name__=='__main__':index()
