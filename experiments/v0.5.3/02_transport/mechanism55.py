"""Fixed-execution diagnostic only; no hypothetical recovery outcomes."""
from pathlib import Path
from collections import defaultdict,Counter
import json, numpy as np
from score51 import _tcp
from verifier55 import predict
from study51 import save
from audit54 import save_rows
import verifier54
from recovery55 import predict as select

read=lambda p:json.loads(Path(p).read_text())
OUT=Path('runs/v53b_report')
def main():
    data=read(OUT/'scores.json')
    index={(a['run'],a['slot'],a['attempt']):a for a in data['attempts']}
    models={'history':read('weights/v53b/verifier.json'),'regular':read('weights/v53b_standard/adapted.json'),
            'augmented':read('weights/v53b/adapted.json')}
    ref=read('weights/v053/verifier.json')
    first=[]
    by=defaultdict(list)
    sens=defaultdict(Counter)
    for j in read('logs/v53b_plan.json')['jobs']:
        if j['split']!='test':continue
        root=Path('runs',j['name'])
        xyz=np.load(root/'centers.npy')
        robot=np.load(root/'measured.npy')
        g=j['label']
        for r in read(root/'results.json'):
            c,i=r['color'],r['i']
            a=r['attempts'][0]
            h=np.asarray(a['frames'])
            probs={k:predict(m,h) for k,m in models.items()}
            probs['legacy']=verifier54.predict(ref,h[:,:13])
            for k,v in probs.items():
                pred=max(v,key=v.get)
                assert k!='augmented' or pred==a['pred']
                d=dict(label=g,seed=r['seed'],sd=j['sd'],A=j['A'],case=r['case'],version=k,truth=a['truth'],
                       pred=pred,ok=a['ok'],right=int(pred==a['truth']),missed=int(pred=='held' and not a['ok']),
                       false_alarm=int(pred!='held' and a['ok']), action=r['action'])
                first.append(d)
                by[k,'All'].append(d);by[k,g].append(d)
            m=r['attempts'][-1]
            steps=slice(m['end']*5-25,m['end']*5)
            p=xyz[steps,i,c];tip=_tcp(robot[steps,i,7:].astype(float))
            z=np.min(p[:,2]-xyz[19,i,c,2])*1000
            gap=np.linalg.norm(p-tip,axis=-1).max()*1000
            tail=index[j['name'],i,len(r['attempts'])]
            for t in [30,35,40,45,50]:
                passes=bool(z>=20-1.e-5 and gap<=t+1.e-5 and not tail['wrong'] and not tail['multi'])
                sens[g][str(t)]+=int(passes)
                if t==40:assert passes==m['ok']
    def stats(items):
        d=dict(n=len(items),**{k:sum(r[k] for r in items) for k in ('right','missed','false_alarm')})
        for t in ['held','miss','descent','slip']:
            d[t]=[sum(r['right'] for r in items if r['truth']==t),sum(r['truth']==t for r in items)]
        return d
    agg={g:{k:stats(rows) for (k,j),rows in by.items() if j==g} for g in ['All',*data['summary']]}
    save_rows(OUT/'verifier_versions.csv',first)
    save(OUT/'mechanism.json',dict(replay=agg,threshold=sens))
    print('SAME_OBSERVATIONS',len(first)//4,agg['All'])
if __name__=='__main__':main()
