"""Train the observer on development data. All training scores are layout-out."""
from pathlib import Path
from collections import Counter
import json, time, sys
import numpy as np
import fitver55
import verifier55
from audit54 import measure
from study51 import save,digest
from study53 import done
import trainrec55 as trainer
from recovery55 import predict

PLAN=Path('logs/v53b_plan.json')
DATA=Path('cache/v53b')
W=Path('weights/v53b')
def read(p):return json.loads(Path(p).read_text())

def observations(plan):
    dev=plan['split']
    tr,va,ts=(set(dev[k]) for k in ['train','val','test'])
    assert not (tr & va or tr & ts or va & ts)
    devjobs=[j for j in plan['jobs'] if j['split']=='dev']
    assert len(devjobs)==20
    rows=[]
    source={}
    for j in devjobs:
        assert done(j)
        root=Path('runs')/j['name']
        cfg=read(root/'config.json')
        assert cfg['weights']==digest('weights/v053/Full_601.pt') and cfg['verifier']==digest(W/'verifier.json')
        assert not ts.intersection(j['seeds'])
        for k in ['results.json','config.json','measured.npy','centers.npy']:
            source[str(root/k)]=digest(root/k)
        xyz=np.load(root/'centers.npy')
        state=np.load(root/'measured.npy')
        records=read(root/'results.json')
        assert len(records)==10
        for r in records:
            s=r['seed']
            assert s in tr|va and s==j['seeds'][r['i']]
            a=r['attempts'][0]
            assert a['start']==4 and a['end']==4+j['A']+26 and len(a['frames'])==a['end']-a['start']+1
            assert np.shape(r['hidden'])==(1024,) and np.isfinite(r['hidden']).all()
            i=r['i']
            z=measure(state[:,i],xyz[:,i],r['color'],a['start'],a['end'])
            assert z['strict']==a['ok'] and z['proxy']==a['truth']
            action=r['action']
            recovered=r['attempts'][-1]['ok'] if len(r['attempts'])==2 else None
            rows.append(dict(seed=s,split='train' if s in tr else 'val',case=r['case'],A=j['A'],truth=a['truth'],
                 ok=a['ok'],frames=a['frames'],hidden=r['hidden'],action=action,recovered=recovered))
    assert len(rows)==200 and {(r['seed'],r['A']) for r in rows}=={(s,k) for s in tr|va for k in (7,10)}
    return rows,source

def main(augmented=False):
    import stress55
    plan=read(PLAN)
    DATA.mkdir(parents=True,exist_ok=True)
    rows,source=observations(plan)
    standard=Path('runs/v53b_standard')
    if augmented:
        assert (standard/'summary.json').is_file()
        reportdir=Path('runs/v53b_recovery')
        root=W
        destination=Path('runs/v53b_verifier/adaptation.json')
        support=read(stress55.PLAN)
        assert support['root']==digest(PLAN)
        extras=[]
        for j in support['jobs']:
            assert done(j) and set(j['seeds']).isdisjoint(plan['split']['test'])
            part=Path('runs',j['name'])
            for k in ['results.json','measured.npy','collection.json','centers.npy','config.json','trace.jsonl']:
                source[str(part/k)]=digest(part/k)
            for r,info in stress55.audited(j):
                subset='train' if r['seed'] in plan['split']['train'] else 'val'
                a=r['attempts'][0]
                extras.append(dict(**info,subset=subset))
                rows.append(dict(seed=r['seed'],split=subset,case='weak',A=j['A'],truth=a['truth'],
                    ok=a['ok'],frames=a['frames'],hidden=r['hidden'],action=None,recovered=None))
        assert len(rows)==400 and {(x['seed'],x['A']) for x in rows[:200]}=={(x['seed'],x['A']) for x in rows[200:]}
        stress55.save_rows(Path('runs/v53b_dev_report/weak.csv'),extras)
        save(Path('runs/v53b_dev_report/weak.json'),extras)
    else:
        reportdir=standard
        root=Path('weights/v53b_standard')
        destination=standard/'adaptation.json'
    root.mkdir(exist_ok=True,parents=True)
    reportdir.mkdir(exist_ok=True,parents=True)
    trainer.OUT=reportdir
    trainer.WEIGHTS=root
    trainer.DATA=DATA/('recovery.json' if augmented else 'standard.json')
    model,scores,report=fitver55.adapt(rows,plan['split']['train'],plan['split']['val'])
    for r,pp in zip(rows,scores):
        r['probs']=pp
        if r['split']=='val':
            np.testing.assert_allclose(list(pp.values()),list(verifier55.predict(model,r['frames']).values()))
    report.update(sha256=source,plan=digest(PLAN),first_attempts_only=True,counts={
        k:dict(Counter(r['truth'] for r in rows if r['split']==k)) for k in ('train','val')})
    save(root/'adapted.json',model)
    save(trainer.DATA,rows)
    report.update(weights=digest(root/'adapted.json'),dataset=digest(trainer.DATA),augmented=augmented)
    save(destination,report)
    print('ADAPTED',report['counts'],report['diagnostics']['val'])
    trainer.main()
    metrics=read(reportdir/'summary.json')
    assert set(metrics['config']['train_layouts'])==set(plan['split']['train'])
    assert set(metrics['config']['val_layouts'])==set(plan['split']['val'])
    for key,m in metrics['metrics'].items():
        path=root/(key+'.json')
        assert digest(path)==m['sha256']
        ck=read(path)
        for r in rows:
            p=predict(ck,r['probs'],r['frames'],r['hidden'])
            assert np.isclose(sum(p.values()),1)
    if augmented:
        contrast={}
        for tag,base in [('standard',Path('weights/v53b_standard')),('augmented',W)]:
            ref=read(base/'adapted.json')
            val=[dict(x,probs=verifier55.predict(ref,x['frames'])) for x in rows if x['split']=='val']
            for weak in (False,True):
                part=[x for x in val if (x['case']=='weak')==weak]
                assert len(part)==40
                refy=fitver55.labels(part)
                predicted=[fitver55.CLASSES.index(max(r['probs'],key=r['probs'].get)) for r in part]
                result={'verifier':fitver55.old.metrics(refy,np.asarray(predicted))}
                for key in metrics['metrics']:
                    result[key]=trainer.evaluate(read(base/(key+'.json')),trainer.arrays(part),part,[{} for _ in part],key)
                contrast[tag+('_weak' if weak else '_regular')]=result
        save(reportdir/'development_ablation.json',contrast)
    print('TRAINING VERIFIED',time.ctime())

if __name__=='__main__':main('--augmented' in sys.argv)
