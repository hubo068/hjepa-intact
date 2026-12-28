"""Read-only evidence check. python verify54.py [results directory], Python 3.9+."""
from pathlib import Path
import csv,json,sys,hashlib,math
def verify(root):
    root=Path(root).resolve()
    def read(k):return json.loads((root/k).read_text(encoding='utf-8'))
    def sha(k):return hashlib.sha256((root/k).read_bytes()).hexdigest()
    files=read('runs/v053_report/files.json')
    for key,h in files.items():
        p=(root/key).resolve()
        assert p.is_relative_to(root) and sha(key)==h,key
    plan=read('logs/v053_plan.json')
    sets=plan['split']
    allids=sets['train']+sets['val']+sets['test']
    assert [len(sets[k]) for k in ('train','val','test')]==[64,16,40]
    assert len(allids)==len(set(allids))==120
    old=read('runs/v053_verifier/summary.json')
    adapt=read('runs/v053_verifier/adaptation.json')
    assert old['train']['n']==540 and old['val']['n']==180 and adapt['train_count']==668
    ids=sum(old['layout_ids'].values(),[])
    assert len(set(ids))==40 and not set(ids)&set(allids)
    meta=read('cache/v053/metadata.json')
    assert len(meta['attempts'])==160
    assert set(map(int,meta['split'])).isdisjoint(sets['test'])
    for r in meta['paired_before_slip']:
        assert r['seed'] in ids and r['seed'] not in old['layout_ids']['0']
        if r['windows']:assert meta['split'][str(r['seed'])]=='train'
    for part in ('train','val'):
        extra=sum(r['windows'] for r in meta['paired_before_slip']) if part=='train' else 0
        assert sum(r.get('windows',0) for r in meta['attempts'] if r['split']==part)+extra==meta['summary'][part]['windows']
    fit=read('runs/v053_fit/summary.json')
    assert fit['config']['deploy']==601 and len(fit['metrics'])==10
    for name,r in fit['metrics'].items():
        if name!='Mean_601':assert (r['actor_change']>0)==name.startswith('Full')
    scores=read('runs/v053_report/scores.json')
    ver=read('logs/v053_deploy.json')
    assert scores['plan_sha256']==ver['plan']==meta['plan_sha256']==sha('logs/v053_plan.json')
    assert scores['verifier_sha256']==adapt['deploy_sha']
    assert scores['n']==len(scores['rows'])==160
    assert len(scores['attempts'])==sum(r['attempts'] for r in scores['rows'])
    by={}
    for g in ('Mean','Full','BC','Head'):
        assert fit['metrics'][g+'_601']['sha256']==ver['models'][g]['sha']==scores['weights'][g]
        by[g]={r['seed']:r for r in scores['rows'] if r['label']==g}
        assert set(by[g])==set(sets['test'])
        summary=scores['summary'][g]
        for f in ['first','first_strict','final','retry','rescued','lost','wrong','multi','first_last','final_last']:
            assert sum(v[f] for v in by[g].values())==summary[f]
        assert summary['final']==summary['first_strict']+summary['rescued']-summary['lost']
        for s,t in by[g].items():
            a=[v for v in scores['attempts'] if v['seed']==s and v['label']==g]
            assert len(a)==t['attempts']==1+int(t['retry'])
            assert t['retry']==(a[0]['pred']!='held')
            assert t['final']==a[-1]['strict'] and t['first_strict']==a[0]['strict']
            assert all(v['strict']==(v['tail_held_steps']==25 and not v['wrong'] and not v['multi']) for v in a)
    raw={}
    for g in ('BC','Mean','Head'):
        key='Full-'+g
        for s in sets['test']:
            assert all(by['Full'][s][k]==by[g][s][k] for k in ['case','color','slot','A'])
        d=[int(by['Full'][s]['final'])-int(by[g][s]['final']) for s in sets['test']]
        v=scores['effects'][key]['final']
        a,b=d.count(1),d.count(-1)
        assert a==v['gain'] and b==v['loss']
        raw[key]=min(1.,2*sum(math.comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))
        assert abs(v['p_exact']-raw[key])<1e-8
    prev=0.
    for i,k in enumerate(sorted(raw,key=raw.get)):
        prev=min(1.,max(prev,(3-i)*raw[k]))
        assert abs(prev-scores['effects'][k]['final']['p_holm'])<1e-8
    print('Verified',len(files),'files. 720 historical examples, 160 demonstration attempts, 160 paired episodes,',len(scores['attempts']),'test attempts. Exact and Holm tests OK.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    verify(sys.argv[1] if len(sys.argv)>1 else 'results')
