"""Local or remote, no dependencies. Recompute paired signs and validate the report files."""
from pathlib import Path
import sys, json, hashlib
from collections import Counter,defaultdict

def checksum(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):d.update(x)
    return d.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def verify(root):
    test=root/'runs/v53b_report'
    files=read(test/'files.json')
    for f,sha in files.items():assert checksum(root/f)==sha,f
    plan=read(root/'logs/v53b_plan.json')
    support=read(root/'logs/v53w_plan.json')
    assert checksum(root/'logs/v53b_plan.json')==support['root']
    tr,va,te=(set(plan['split'][k]) for k in ('train','val','test'))
    assert (len(tr),len(va),len(te),len(tr|va|te))==(80,20,20,120)
    assert len(plan['pilot'])==4 and len(plan['jobs'])==92 and len(support['jobs'])==20
    for j in support['jobs']:assert not set(j['seeds'])&te
    old=read(root/'runs/v53b_pilot_report/scores.json')
    assert all(r['repaired'] for r in old['repairs']) and old['n_matched']==40 and len(old['rows'])==80
    dev=root/'runs/v53b_dev_report'
    devdata=read(dev/'scores.json')
    weak=read(dev/'weak.json')
    assert len(weak)==devdata['n']==200 and len(devdata['ids'])==100
    assert {(w['seed'],w['A']) for w in weak}=={(s,a) for s in tr|va for a in (7,10)}
    for name,ids in (('val',va),('train',tr)):
        x=read(dev/'events.json')[name]
        assert x['loss']==len(x['cases'])==sum(a['unforced_loss'] for a in devdata['attempts'] if a['seed'] in ids)
        assert all(a['seed'] in ids for a in x['cases'])
    for k in ['v53b_recovery','v53b_standard']:
        v=read(root/f'runs/{k}/summary.json')
        assert set(v['config']['train_layouts'])==tr and set(v['config']['val_layouts'])==va
        assert len(v['metrics'])==6
    d=read(test/'scores.json')
    assert d['plan_sha256']==checksum(root/'logs/v53b_plan.json')
    assert d['n']==720==len(d['rows']) and set(d['ids'])==te
    a=defaultdict(list)
    for r in d['attempts']:
        assert not r['strict_drop'] or r['unforced_loss']
        assert r['strict']==(r['tail_held_steps']==25 and not (r['wrong'] or r['multi']))
        a[r['run'],r['slot']].append(r)
    groups=plan['methods']
    assert len(a)==720 and len(groups)==6
    cells={}
    for r in d['rows']:
        ats=a[r['run'],r['slot']]
        assert len(ats)==1+int(r['action']!='accept')
        assert r['first_strict']==ats[0]['strict'] and r['final']==ats[-1]['strict']
        assert r['carry']==(r['final'] and ats[-1]['xy_mm']>=60-1e-5)
        cells[r['label'],r['seed'],r['sd'],r['A']]=r
    assert len(cells)==720
    for s in te:
        ts=[cells[g,s,sd,A] for sd in plan['seeds'] for A in (7,10) for g in groups]
        assert len({(r['slot'],r['case'],r['color'],r['bias']) for r in ts})==1
    for g in groups:
        rows=[r for r in d['rows'] if r['label']==g]
        assert len(rows)==120
        for f in ('first_strict','final','carry','first_drop','missed_retry','rescued','lost','retry'):
            assert sum(r[f] for r in rows)==d['summary'][g][f]
    raw={}
    for g in groups[1:]:
        ds=[sum(int(cells['Joint',s,sd,A]['final'])-int(cells[g,s,sd,A]['final'])
                for sd in plan['seeds'] for A in (7,10)) for s in te]
        # Exact null over layout signs. Full enumeration by subset sums.
        counts=Counter({0:1})
        for delta in ds:
            y=Counter()
            for k,v in counts.items():y[k]+=v;y[k+delta]+=v
            counts=y
        p=sum(v for k,v in counts.items() if abs(2*k-sum(ds))>=abs(sum(ds)))/2**len(ds)
        key='Joint-'+g
        raw[key]=p
        stat=d['effects'][key]['final']
        assert abs(stat['p_exact']-p)<1e-9 and abs(stat['pp']-100*sum(ds)/120)<1e-9
    m=0.
    for i,k in enumerate(sorted(raw,key=raw.get)):
        m=min(1.,max(m,(5-i)*raw[k]))
        assert abs(d['effects'][k]['final']['p_holm']-m)<1e-9
    challenge=read(root/'runs/v53c_report/scores.json')
    assert len(challenge['rows'])==160 and challenge['ids']==plan['split']['test'][:10]
    assert challenge['plan_sha256']==checksum(root/'logs/v53c_plan.json')
    assert len({(r['label'],r['seed'],r['sd'],r['A']) for r in challenge['rows']})==160
    for g,stats in challenge['summary'].items():
        rr=[r for r in challenge['rows'] if r['label']==g]
        assert len(rr)==40 and sum(r['final'] for r in rr)==stats['final']
    print(f"Verified {len(files)} files. 40 pilot, 200 development, 200 weak-grip, 720 paired evaluations and 160 challenge trials. {len(d['attempts'])} main test attempts. Matched {d['n_matched']}/20 layouts. Exact tests + Holm checked.")
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    verify(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
