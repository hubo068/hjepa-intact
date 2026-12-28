"""Check the downloaded compact evidence from the project root using Python stdlib.
Use: python verify_report51.py          (local results/)
     python src/verify_report51.py .    (A10 project root, after export51)
"""
from pathlib import Path
from hashlib import sha256
import sys, json, csv
from collections import Counter, defaultdict

def verify(root):
    root=Path(root).resolve()
    report=root/'runs/v051_report'
    read=lambda path:json.loads((root/path).read_text(encoding='utf8'))
    files=read(report/'files.json')
    for name,expected in files.items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256(p.read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Missing or changed product: '+name)
    check=read('runs/v051_check/check.json')
    fit=read('runs/v052_fit/summary.json')
    assert check['passed'] and check['episodes']==45 and check['windows']==5153
    assert fit['config']['split_sha256']==check['split_sha256']
    assert fit['config']['norm_sha256']==check['norm_sha256']
    assert fit['config']['encoder_actor_sha256']==check['base_sha256']
    assert len(fit['metrics'])==17 and fit['config']['seed_for_simulation']==601
    assert all(t['variance_rows_frozen'] and t['other_modules_frozen'] for t in fit['metrics'].values())
    bounded=read(report/'bounded.json')
    assert len(bounded['rows'])==96
    assert len({(r['method'],r['seed']) for r in bounded['rows']})==96
    plan=read('logs/v051_probe_plan.json')
    meta=read('cache/v052_sim/metadata.json')
    assert len(plan['jobs'])==72
    assert [r['seed'] for r in plan['source'] if r['eligible']][:20]==plan['selected']
    assert set(map(int,meta['split'])).isdisjoint(plan['selected'])
    assert len({r['seed'] for r in bounded['rows']} & set(plan['selected']))==0
    data=read(report/'picks.json')
    rows=data['rows']
    assert len(rows)==720
    keys=set()
    groups=defaultdict(list)
    for row in rows:
        group=row['mode']+'_'+row['label']
        groups[group].append(row)
        keys.add((group,row['seed'],row['color']))
        assert row['target_held']==(row['held_steps']>=15)
        assert row['success']==(row['target_held'] and not (row['wrong'] or row['multi']))
        assert row['tcp_source']=='per_step' and row['positions']=='center'
        assert row['direction_invalid']==0 and row['arm']==1
    assert len(keys)==720
    for name,rs in groups.items():
        expected=plan['selected'] if name.startswith(('free_','geometry_')) else plan['selected'][:10]
        assert {(r['seed'],r['color']) for r in rs}=={(s,c) for s in expected for c in (0,2)}
        by=Counter(r['seed'] for r in rs if r['success'])
        stat=data['summary'][name]
        assert stat['both']==sum(v==2 for v in by.values())
        assert stat['n']==len(rs) and stat['wins']==sum(by.values())
    for k,n in {'motion':480,'training':17,'picks':720,'bounded':96}.items():
        with (report/(k+'.csv')).open(encoding='utf8',newline='') as f:
            assert len(list(csv.DictReader(f)))==n
    print('Verified',len(files),'files,',len(fit['metrics']),'checkpoints in summary, 96 full + 720 designated trials')
    for k in ('geometry_geometry','free_skill_intact','free_T1','free_T2','free_T3','free_T4','free_BC'):
        r=data['summary'][k]
        print(k,r['wins'],r['n'],'both',r['both'],'wrong',r['wrong'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run verification without -O')
    verify(sys.argv[1] if len(sys.argv)>1 else 'results')
