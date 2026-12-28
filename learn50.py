"""Train nested recovery heads. All labels are generated offline from archived physics."""
import json,os
from collections import Counter,defaultdict
from pathlib import Path
import cv2,numpy as np
from scipy.special import expit
from learn45 import label,fit,counts,heldout
from context50 import Memory,names,vector,physical_inputs,MODES
from worker45 import actor,logits
from worker50 import actions

TRAIN=Path('runs/v050_learn')
OUT=Path('runs/v050_report')
WEIGHTS=Path('weights/v050')


def collect():
    cv2.setNumThreads(1)
    live=actor()
    missing=Counter()
    stage=Counter()
    covered=set()
    observed=set()
    with (TRAIN/'samples.jsonl').open('x') as f:
        for d in sorted(Path('runs').glob('v04[45]_*')):
            if not all((d/t).is_file() for t in ('trace.jsonl','config.json','results.json')): continue
            cfg=json.loads((d/'config.json').read_text())
            split='hold' if d.name.startswith('v045_confirm_') else 'fit'
            slots=defaultdict(Memory)
            previous={}
            n=0
            for line in (d/'trace.jsonl').open():
                x=json.loads(line)
                i,q=x['i'],x['q']
                m=slots[i]
                last=previous.get(i)
                previous[i]=x
                m.observe(q,x['obs'],x['det'],x['wrist'],None if last is None else last['sent'][-1])
                observed.add((d.name,i))
                if last is None: continue
                event=next((e for e in x['events'] if e['kind']=='grasp'),None)
                if event:phase='grasp'
                elif last['stage']=='carry':phase='carry'
                else:continue
                # Match the deployed input: arm, object and command of the preceding packet.
                # Selections after a redirect must not rewrite the active colour.
                a,c=last['arm'],last['color']
                if x['arm']!=a:raise ValueError((d,i,q))
                ps=[d/f'{i}_{q:03}_{cam}.jpg' for cam in range(3)]
                if not all(p.exists() for p in ps):
                    missing[split]+=1
                    continue
                ctx=m.context(a,c,phase)
                images=[cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB) for p in ps]
                base=physical_inputs(images,ctx)
                act=actions(live,images,ctx)
                y,_,_=label(dict(x,arm=a))
                stage[str(m.tracker.last['stage'])]+=1
                covered.add((d.name,i))
                row=dict(split=split,run=d.name,i=i,q=q,seed=cfg['seeds'][i],phase=phase,
                         arm=a,color=c,label=y,stage=m.tracker.last['stage'],
                         base=base.tolist(),actions=act.tolist())
                print(json.dumps(row,allow_nan=False),file=f)
                n+=1
            f.flush()
            print(d.name,split,n,'total',sum(stage.values()),flush=True)
    report=dict(missing=dict(missing),phase=dict(stage),episodes=len(observed),with_feedback=len(covered))
    (TRAIN/'index.json').write_text(json.dumps(report,indent=2))


def evaluate():
    data=list(map(json.loads,(TRAIN/'samples.jsonl').read_text().splitlines()))
    report=json.loads((TRAIN/'index.json').read_text())
    y=np.array([r['label'] for r in data],int)
    s=np.array([r['seed'] for r in data],int)
    tr=np.array([r['split']=='fit' for r in data])
    assert not set(s[tr]) & set(s[~tr])
    report['split']={key:dict(seeds=np.unique(s[b]).tolist(),n=int(b.sum()),positives=int(y[b].sum()))
                     for key,b in [('fit',tr),('hold',~tr)]}
    report['models']={}
    results={}
    WEIGHTS.mkdir(exist_ok=False)
    for mode in MODES:
        X=np.array([vector(mode,r['base'],r['actions']) for r in data])
        out=np.empty(len(X))
        out[tr]=heldout(X[tr],y[tr],s[tr],[[k] for k in np.unique(s[tr])])
        h=fit(X[tr],y[tr],s[tr])
        np.savez(WEIGHTS/(mode+'.npz'),names=np.asarray(names(mode)),**h)
        out[~tr]=expit(logits(h,X[~tr]))
        assert np.isfinite(out).all()
        results[mode]=out
        report['models'][mode]=dict(dims=X.shape[1],oof=counts(y[tr],out[tr]),hold=counts(y[~tr],out[~tr]))
        print(mode,report['models'][mode],flush=True)
    report['contrast']={}
    for name,b in [('fit_oof',tr),('hold',~tr)]:
        ref=results['noactor']>=.5
        pred=results['task']>=.5
        report['contrast'][name]=dict(flips=int(sum((ref!=pred)&b)),
            better=int(sum((pred==y)&(ref!=y)&b)),worse=int(sum((pred!=y)&(ref==y)&b)))
    report['median_action_change']={k:np.median([abs(np.array(r['actions'][j])-r['actions'][j-1])
             for r in data if r['split']=='hold'],0).tolist() for j,k in [(1,'history'),(2,'task')]}
    with (TRAIN/'predictions.jsonl').open('x') as f:
        for i,r in enumerate(data):
            print(json.dumps({**{k:v for k,v in r.items() if k not in ('base','actions')},
                   **{m:float(v[i]) for m,v in results.items()}},allow_nan=False),file=f)
    (OUT/'learning.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('TRAIN50_OK',report['split'])


if __name__=='__main__':
    import sys
    OUT.mkdir(exist_ok=True)
    if '--cached' not in sys.argv:
        TRAIN.mkdir()
        collect()
    evaluate()
