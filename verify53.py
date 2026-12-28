"""Local review of the sealed V0.5.2 supplemental package. Python 3.9+."""
import csv,sys,json,hashlib
from pathlib import Path
from collections import Counter

def verify(base):
    base=Path(base).resolve()
    d=base/'runs/v052p_report'
    read=lambda f:json.loads((base/f).read_text(encoding='utf-8'))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=read(d/'files.json')
    for k,h in files.items():
        p=(base/k).resolve()
        if not p.is_relative_to(base) or sha(p)!=h:raise ValueError(k)
    panel=read('logs/v052p_plan.json')
    ids=panel['split']
    assert len(set(ids['train']+ids['val']+ids['test']))==120
    assert len(panel['jobs'])==60
    meta=read('cache/v052p/metadata.json')
    assert meta['plan_sha256']==sha(base/'logs/v052p_plan.json')
    assert len(meta['checks'])==100 and len(meta['episodes'])==200
    for part in ('train','val'):
        selected={r['seed'] for r in meta['checks'] if r['split']==part and r['accepted']}
        assert selected.issubset(ids[part]) and meta['summary'][part]['windows']==48*len(selected)
        assert all(r['matched'] for r in meta['checks'] if r['seed'] in selected)
        assert all(r['accepted_hold'] for r in meta['episodes'] if r['seed'] in selected)
    tr=read('runs/v052p_fit/summary.json')
    cert=read('logs/v052p_trained.json')
    assert cert['run_sha']==sha(base/'runs/v052p_fit/summary.json')
    assert len(tr['metrics'])==18 and tr['config']['deploy']==601
    for k,v in tr['metrics'].items():
        assert cert['weights'][k]==v['sha256']
        assert v['steps']==tr['config']['steps'] and v['other_modules_frozen'] and v['variance_rows_frozen']
        assert (v['max_actor_delta']>0)==(v['group'] not in ('Head','BC'))
    p=read(d/'scores.json')
    h=read(d/'hold.json')
    assert len(p['rows'])==400
    groups=set(r['label'] for r in p['rows'])
    assert len(groups)==10 and groups==set(p['summary'])
    for g in p['summary']:
        rows=[r for r in p['rows'] if r['label']==g]
        assert {(v['seed'],v['color']) for v in rows}=={(s,c) for s in ids['test'] for c in (0,2)}
        cnt=Counter(r['seed'] for r in rows if r['success'])
        stat=p['summary'][g]
        assert stat['n']==len(rows)==40 and stat['both']==sum(n==2 for n in cnt.values())
        assert sum(cnt.values())==stat['wins']==h[g]['success']
        assert sum(r['wrong'] for r in rows)==stat['wrong']
        assert h[g]['continuous']<=h[g]['last135']==stat['final']
        for r in rows:
            assert r['success']==(r['held_steps']>=15 and not r['wrong'] and not r['multi'])
    for k,ctr in p['effects'].items():
        a,b=k.split('-')
        assert p['summary'][a]['wins']-p['summary'][b]['wins']==ctr['gain']-ctr['loss']
    refs=read(d/'reference.json')
    assert refs['summary']['Full']['wins']==p['summary']['Full']['wins']
    with (d/'reference.csv').open(encoding='utf8',newline='') as f:rs=list(csv.DictReader(f))
    assert len(rs)==80
    for k in ('Mean','Nearest'):
        vv=[v for v in rs if v['label']==k]
        assert {(int(v['seed']),int(v['color'])) for v in vv}=={(s,c) for s in ids['test'] for c in (0,2)}
        assert sum(v['success']=='True' for v in vv)==refs['summary'][k]['wins']
    print('Verified',len(files),'files, 200 demonstrations, 18 weights in manifest, 400 primary + 80 extra trials')
    print('Settled',p['n_matched'],'of 20 layouts')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    verify(sys.argv[1] if len(sys.argv)>1 else 'results')
