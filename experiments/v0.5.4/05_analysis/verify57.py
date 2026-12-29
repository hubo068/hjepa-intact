"""Recheck the compact V0.5.4 evidence on either machine, using only the standard library."""
import argparse,csv,hashlib,json
from pathlib import Path
from collections import Counter

def check(root):
    def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    def read(f):return json.loads((root/f).read_text(encoding='utf-8'))
    def tab(f):
        with (root/f).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
    summary=read('summary.json')
    jobs={b['name']:b for b in read('jobs.json')}
    rows=[json.loads(v) for v in (root/'rollouts.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows)==386==len(tab('rollouts.csv'))==summary['n']
    assert len(jobs)==47==summary['batches']
    assert Counter(r['run'] for r in rows)==Counter({k:v['slots'] for k,v in jobs.items()})
    index={(r['run'],r['slot']):r for r in rows}
    assert len(index)==len(rows)
    counts=Counter()
    for r in rows:
        label=r['panel']+'_'+r['method']
        counts[label]+=1
        if r['panel']=='original':
            assert 'pass_all' not in r and 'pieces' not in r
            continue
        if r['reset_at']:continue
        if r.get('pieces'):
            for p in r['pieces']:
                assert p['strict']==all(p[k] for k in ['held','carry','stable','released'])
            assert r['pass_all']==(r['retract'] and all(p['strict'] for p in r['pieces']))
        if r['panel']=='buttons':
            assert r['read_card'] is None and r['trigger'] is None
            assert r['native_at']==(max(r['observed']) if None not in r['observed'] else None)
            assert r['ordered_proxy']==(r['order']==r['expected'] and r['release'] and not r['overlap'] and r['retract'])
        if r['mode']=='fruit':
            assert r['apple_pass']==(all(r[k] for k in ['visible','apple_held','apple_stable','apple_released','retract']) and not r['bread_stray'])
    assert counts==Counter({k:g['n'] for k,g in summary['groups'].items()})
    pairs=tab('pairs.csv')
    assert len(pairs)==126
    for panel,v in summary['pairs'].items():
        p=[t for t in pairs if t['panel']==panel]
        assert len({(t['seed'],t['color']) for t in p})==len(p)==v['all']['n']
        assert len({t['seed'] for t in p})==v['all']['layouts']
        for t in p:
            for key,num in [('control','x'),('candidate','y')]:
                r=index[t[key+'_run'],int(t['slot'])]
                assert r['seed']==int(t['seed']) and r['panel']==panel and r['method']==t[key]
                assert int(bool(r[t['metric']]))==int(t[num]) and r.get('color','all')==t['color']
        d=v['all']
        assert sum(int(t['x']) for t in p)==d['control']
        assert sum(int(t['y']) for t in p)==d['candidate']
        assert sum(t['x']<t['y'] for t in p)==d['gain']
        assert sum(t['x']>t['y'] for t in p)==d['loss']
        assert d['gain']-d['loss']==d['candidate']-d['control']
        bad={t['seed'] for t in p if float(t['delta_mm'])>1.}
        good=[t for t in p if t['seed'] not in bad]
        assert len(good)==v['within_1mm'].get('n',0)
        print(panel,d['control'],d['candidate'],'/',len(p),'paired, within 1 mm:',len(good))
    assert len(tab('pieces.csv'))==sum(len(r.get('pieces') or []) for r in rows)
    checked=0
    for line in (root/'files.sha256').read_text().splitlines():
        digest,f=line.split('  ')
        assert f==Path(f).name and sha(root/f)==digest,f
        checked+=1
    assert checked>=9
    print('Checked',len(jobs),'batches',len(rows),'slots',len(pairs),'pairs',checked,'files')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results/runs/v054_report'))
    check(p.parse_args().root)
