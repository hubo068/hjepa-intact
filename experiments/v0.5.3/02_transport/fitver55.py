"""A10 project root: PYTHONPATH=src python -B src/fitver55.py
V0.5.3b training on archived simulations only, plus optional development refit.
"""
from pathlib import Path
import csv, json, hashlib
import numpy as np
import verifier55 as V
import verifier54 as old
from verifier55 import CLASSES, WEIGHTS, OUT
CACHE=OUT/'archive.npz'

def read(p):
    return json.loads(Path(p).read_text())

def save(p,x):
    with Path(p).open('x') as f:
        json.dump(x,f,allow_nan=False,separators=(',',':'))

def archive():
    """Get old control observations, never resetting the simulator."""
    import cv2
    cv2.setNumThreads(1)
    def rgb(folder,i,q,cam):
        x=cv2.imread(str(folder/f'{i}_{q:03}_{cam}.jpg'))
        if x is None:raise FileNotFoundError((folder,i,q,cam))
        return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
    def job(j,panel,fold):
        p=Path('runs')/j['name']
        m=np.load(p/'measured.npy')
        centers=np.load(p/'centers.npy')
        if panel=='v053':
            records=read(p/'results.json')
        else:
            records=[dict(i=i,seed=s,color=j['color'],case='historical',
                          attempts=[dict(start=4,end=27)]) for i,s in enumerate(j['seeds'])]
        wanted={(r['i'],a['end']+k) for r in records for a in r['attempts'] for k in (-9,-6,-3,0)}
        with (p/'trace.jsonl').open() as f:
            trace={(x['i'],x['q']):x for x in map(json.loads,f) if (x['i'],x['q']) in wanted}
        for r in records:
            i,c,s=r['i'],r['color'],r['seed']
            assert j['seeds'][i]==s
            for n,a in enumerate(r['attempts'],1):
                seq=[None]*10
                for k in (-9,-6,-3,0):
                    q=a['end']+k
                    obs=m[5*q-1,i]
                    row=trace.get((i,q))
                    if row is None:
                        # At the last observation of a second attempt, the historical
                        # trace stores the two detector-derived features in the frame.
                        assert n==2 and k==0
                        det=np.zeros((3,2,3))
                    else:
                        np.testing.assert_allclose(obs,row['obs'],atol=1.e-5,rtol=0.)
                        obs,det=row['obs'],row['det']
                    x=V.frame(obs,det,rgb(p,i,q,0),rgb(p,i,q,2),c)
                    if row is None:x[6:8]=a['frame'][6:8]
                    if k==0 and 'frame' in a:
                        np.testing.assert_allclose(x[:13],a['frame'],atol=1.e-5,rtol=0.)
                    seq[9+k]=x
                u=np.r_[:20,5*a['start']:5*a['end']]
                truth=old.truth(centers[u,i],m[u,i],c)
                assert a.get('truth',truth)==truth
                meta=dict(panel=panel,fold=fold.get(s,-1),seed=s,method=j['label'],
                          attempt=n,color=c,case=r['case'],truth=truth,baseline=a.get('pred',''),
                          strict=a.get('ok',None))
                yield meta,V.features(seq)
    rows=[]
    xx=[]
    def add(j,panel,fold):
        for r,x in job(j,panel,fold):
            rows.append(r)
            xx.append(x)
        if len(rows)%100==0:print('archive',len(rows),flush=True)
    plan=read('logs/v053_plan.json')
    rng=np.random.default_rng(550041)
    fold={int(s):k%4 for k,s in enumerate(rng.permutation(sorted(plan['split']['test'])))}
    for j in plan['jobs']:add(j,'v053',fold)
    for panel,j,_ in old._jobs():add(j,panel,{})
    assert len(rows)==160+236+720
    assert len(set(r['seed'] for r in rows))==160
    assert sum(r['fold']>=0 for r in rows)==236
    np.savez_compressed(CACHE,xx=np.stack(xx),rows=json.dumps(rows),names=V.NAMES)
    print('archived',len(rows),flush=True)

def history():
    with np.load(CACHE,allow_pickle=False) as d:
        assert d['names'].tolist()==V.NAMES
        return json.loads(str(d['rows'])),d['xx']

def fit(x,y):
    from sklearn.ensemble import RandomForestClassifier
    rf=RandomForestClassifier(n_estimators=128,min_samples_leaf=2,max_depth=12,
                              random_state=550043,n_jobs=1,class_weight='balanced_subsample')
    rf.fit(x,y)
    trees=[]
    for est in rf.estimators_:
        t=est.tree_
        rows=[]
        for i,c in enumerate(t.feature):
            if c<0:
                p=t.value[i,0]
                a=np.zeros(4)
                a[rf.classes_]=p/p.sum()
                rows.append([-1,*a.tolist()])
            else:rows.append([int(c),float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i])])
        trees.append(rows)
    model=dict(version='v53b',classes=list(CLASSES),features=V.NAMES,trees=trees,
               counts=np.bincount(y,minlength=4).tolist(),
               training='Random forest 128, max_depth=12, min_leaf=2, balanced subsample, seed 550043')
    expected=np.zeros((len(x),4))
    expected[:,rf.classes_]=rf.predict_proba(x)
    np.testing.assert_allclose(V.probabilities(model,x),expected,atol=1.e-8)
    return model

def labels(rows):
    return np.array([CLASSES.index(r['truth']) for r in rows],int)

def predict_oof(x,y,ids,fold):
    out=np.zeros((len(y),4))
    for i in sorted(set(fold)-{-1}):
        v=fold==i
        assert not set(ids[~v]) & set(ids[v])
        model=fit(x[~v],y[~v])
        out[v]=V.probabilities(model,x[v])
    return out

def adapt(records,train_seeds,val_seeds):
    """Return (new model, scores in original order, validation diagnostics).
    Each row supplies seed, frames (10 or more), truth. Training predictions
    exclude the complete layout. Validation data never enter fit().
    """
    rows,xx=history()
    train,val=set(train_seeds),set(val_seeds)
    ids=np.array([r['seed'] for r in records])
    if (train & val or not set(ids)<=train|val or
        {r['seed'] for r in rows}&(train|val) or
        len(set(ids)&train)<2):raise ValueError('invalid or overlapping layout groups')
    for r in records:
        if r.get('split')=='test':raise ValueError('cannot adapt on test')
    idx=np.isin(ids,list(train))
    f={int(seed):i%4 for i,seed in enumerate(np.random.default_rng(550047).permutation(sorted(set(ids)&train)))}
    x=np.stack([V.features(r['frames']) for r in records])
    y=labels(records)
    joined=np.vstack((xx,x[idx]))
    target=np.r_[labels(rows),y[idx]]
    groups=np.r_[[r['seed'] for r in rows],ids[idx]]
    fold=np.array([f.get(s,-1) for s in groups])
    pp=predict_oof(joined,target,groups,fold)
    model=fit(joined,target)
    pred=np.zeros((len(y),4))
    pred[idx]=pp[len(rows):]
    if (~idx).any():pred[~idx]=V.probabilities(model,x[~idx])
    base=V.probabilities(read(WEIGHTS),x)
    scores=[dict(zip(CLASSES,map(float,p))) for p in pred]
    report=dict(history=len(rows),fold=f,diagnostics={})
    for name,g in [('train_oof',idx),('val',~idx)]:
        report['diagnostics'][name]=dict(base=old.metrics(y[g],base[g].argmax(1)),
                                        updated=old.metrics(y[g],pred[g].argmax(1)))
    return model,scores,report

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    WEIGHTS.parent.mkdir(exist_ok=True,parents=True)
    if not CACHE.is_file():archive()
    rows,x=history()
    ids=np.array([r['seed'] for r in rows])
    y=labels(rows)
    fold=np.array([r['fold'] for r in rows])
    prob=predict_oof(x,y,ids,fold)
    first=np.array([r['attempt']==1 for r in rows])
    baseline=np.array([CLASSES.index(r['baseline']) if r['baseline'] else -1 for r in rows])
    report=dict(protocol='4-fold group predictions on 40 historical V0.5.3 layouts. Fixed V0.5.3 deploy comparator. All old simulation rows are development data.',
                archive=len(rows),groups={})
    for name,g in [('first',first),('retry',~first),('full_first',first & [r['method']=='Full' for r in rows])]:
        g=g&(fold>=0)
        result=dict(baseline=old.metrics(y[g],baseline[g]),oof=old.metrics(y[g],prob[g].argmax(1)))
        print(name,result,flush=True)
        report['groups'][name]=result
    model=fit(x,y)
    fitted=V.probabilities(model,x)
    keep=[]
    for i,r in enumerate(rows):
        if fold[i]<0:continue
        keep.append(dict(**r,oof=CLASSES[prob[i].argmax()],fitted=CLASSES[fitted[i].argmax()],
                         **{'p_'+k:float(v) for k,v in zip(CLASSES,prob[i])}))
    report['cases']=[r for r in keep if r['seed'] in (12892268,12724990) and r['attempt']==1]
    print('cases',[(r['seed'],r['method'],r['truth'],r['oof']) for r in report['cases']])
    save(WEIGHTS,model)
    with (OUT/'oof.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(keep[0]));w.writeheader();w.writerows(keep)
    report['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [CACHE,WEIGHTS,OUT/'oof.csv',Path(__file__),Path(V.__file__)]}
    save(OUT/'summary.json',report)
if __name__=='__main__':main()
