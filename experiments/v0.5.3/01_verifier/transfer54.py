"""Preserve the initial historical verifier and refit with the new supervised train rollouts.
No test records are opened during adaptation.
"""
import json,os,csv,time,cv2
import numpy as np
from pathlib import Path
import verifier54 as V
from study51 import digest,save
OUT=Path('runs/v053_verifier')
BASE=Path('weights/v053/verifier_initial.json')
def read(p):return json.loads(Path(p).read_text())
def observed(j):
    p=Path('runs')/j['name']
    slots=[[] for s in j['seeds']]
    for r in map(json.loads,(p/'trace.jsonl').open()):slots[r['i']].append(r)
    def rgb(i,q,c):
        return cv2.cvtColor(cv2.imread(str(p/f'{i}_{q:03}_{c}.jpg')),cv2.COLOR_BGR2RGB)
    verifier=read(V.WEIGHTS if j['split']=='test' else BASE)
    for rec in read(p/'results.json'):
        i,c=rec['i'],rec['color']
        for a,att in enumerate(rec['attempts']):
            f=[None]*10
            for k in (-9,-6,-3,0):
                q=att['end']+k
                if q==len(slots[i]):
                    f[9+k]=np.array(att['frame'])
                else:
                    row=slots[i][q]
                    f[9+k]=V.frame(row['obs'],row['det'],rgb(i,q,0),rgb(i,q,2),c)
            x=V._features(f)
            np.testing.assert_allclose(V._prob(verifier,x),[att['prob'][k] for k in V.CLASSES],atol=1e-7)
            yield dict(seed=rec['seed'],color=c,case=rec['case'],attempt=a+1,truth=att['truth'],method=j['label']),x
def score(model,x,y):return V.metrics(y,V._prob(model,x).argmax(1))
def main():
    cv2.setNumThreads(1)
    plan=read('logs/v053_plan.json')
    if not BASE.exists():
        assert digest(V.WEIGHTS)==read('logs/v053_collect.json')['verifier']
        with BASE.open('xb') as f:f.write(V.WEIGHTS.read_bytes())
    old=read(BASE)
    start=time.time()
    hist=[(r,v) for p,j,f in V._jobs() for r,v in V._samples(p,j,f)]
    assert len(hist)==720
    print('Historical records',len(hist),time.time()-start,flush=True)
    jobs=[j for j in plan['jobs'] if j['split']=='demo']
    for _ in range(900):
        if all(Path('logs',j['name']+'.exit').exists() for j in jobs):break
        time.sleep(2)
    assert all(Path('logs',j['name']+'.exit').read_text().strip()=='0' for j in jobs)
    demo=[(r,x) for j in jobs for r,x in observed(j)]
    assert len(demo)==160
    for r,x in demo:
        r['split']='train' if r['seed'] in plan['split']['train'] else 'val'
        assert r['seed'] in plan['split'][r['split']]
    rows=hist+demo
    train=np.array([r['split']=='train' for r,x in rows])
    assert sum(train)==668 and set(r['seed'] for r,x in rows).isdisjoint(plan['split']['test'])
    X=np.stack([x for r,x in rows])
    y=np.array([V.CLASSES.index(r['truth']) for r,x in rows])
    more=np.arange(len(rows))>=len(hist)
    first=np.array([r.get('attempt')==1 for r,x in rows])
    model=V.fit(X[train],y[train])
    report=dict(historical_sha=digest(BASE),train_count=int(train.sum()),rule='Add all 128 attempts on 64 demo-train layouts. Same features, loss, scaling convention and iteration count. No selection on outcomes.',scores={})
    for key,mask in [('historical_val',~more&~train),('demo_val',more&~train),('demo_first_val',more&first&~train),('demo_first_train',more&first&train)]:
        report['scores'][key]=dict(initial=score(old,X[mask],y[mask]),updated=score(model,X[mask],y[mask]))
        print(key,report['scores'][key],flush=True)
    tmp=Path('weights/v053/verifier_adapt.json')
    save(tmp,model)
    report['deploy_sha']=digest(tmp)
    assert not Path('logs/v053_deploy.json').exists()
    assert digest(V.WEIGHTS)==digest(BASE)
    save(OUT/'adaptation.json',report)
    os.replace(tmp,V.WEIGHTS)
    print('Deployed',digest(V.WEIGHTS))
if __name__=='__main__':main()
