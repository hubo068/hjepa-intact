"""Verify the predeclared V054 supplement and aggregate without selecting episodes.

python -B src/report58.py dev|fresh OUT [--follow]
OUT must be a new directory. The two splits are independent, paired within split.
"""
import csv,json,sys,math
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import combinations
import numpy as np
from score58 import L,D,digest,read,batch,summarize,gap

POLICIES=['Geo','End','BC','Head','Full']
CORE=['controller58.py','timing58.py','bench58.py','worker58.py','endpoint58.py']
PRE_EXTENSION='cb7a9301b576590086644e4fb684d7e4fa2222887adef139ede3570144cfd6d3'

def pair(a,b):
    """One observation per layout. Exact two-sided sign test on discordances."""
    assert set(a)==set(b) and len(a)
    delta=np.array([int(a[k])-int(b[k]) for k in sorted(a)])
    pos=int((delta>0).sum());neg=int((delta<0).sum());d=pos+neg
    p=min(1.,sum(math.comb(d,k) for k in range(min(pos,neg)+1))*2/2**d)
    samples=np.random.default_rng(580633).choice(delta,(20000,len(a)),replace=True).mean(axis=1)
    return dict(n=len(a),wins=pos,losses=neg,difference=float(delta.mean()),
                ci=np.quantile(samples,[.025,.975]).tolist(),p=p)

def holm(comparisons):
    best=0.
    for i,r in enumerate(sorted(comparisons,key=lambda x:x['p'])):
        best=max(best,min(1.,r['p']*(len(comparisons)-i)))
        r['holm']=best

def save_table(path,rows):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def label(j):
    if j.get('clearance'):
        assert j['source']=='Full' and j['time']=='base' and j['fix']=='both' and j['edge']
        return 'Clear'
    return {(j['source'],'risk','both',True):j['source'],('Full','base','free',True):'Base',
        ('Full','base','both',True):'Wrist',
        ('Full','risk','free',True):'Timing',('Full','risk','both',False):'NoEdge'}[
        j['source'],j['time'],j['fix'],j['edge']]

def inspect(entry):
    name=entry['name']
    j=entry['job'];d=D/name
    cfg=read(d/'config.json')
    assert j==cfg['job'] and cfg['limit']==600 and abs(cfg['dt']-1/30)<1.e-7
    for s in CORE+(['clearance58.py'] if j.get('clearance') else []):
        path=Path('src')/s
        if cfg['code'][s]!=digest(path):
            import hashlib
            assert s=='bench58.py' and not j.get('clearance') and cfg['code'][s]==PRE_EXTENSION
            optional=b"        if j.get('clearance'):\n            from clearance58 import Controller\n"
            assert hashlib.sha256(path.read_bytes().replace(optional,b'')).hexdigest()==PRE_EXTENSION
    rows=batch(name)
    assert not any(x['reset'] for x in rows[0]),'episode ended early, inspect before reporting'
    with np.load(d/'state.npz') as data:
        xyz=data['objects'][[20,24],:,:,:3]
        arm=data['arm'][20]
    hashes={s.name:digest(s) for s in (d/'state.npz',d/'trace.jsonl',d/'config.json',d/'restore.json')}
    return rows,xyz,arm,hashes,max(read(d/'restore.json').values())

def summary(rows):
    e,p,l=rows
    s=summarize(*rows)
    s['schedule']=dict(Counter('-'.join(map(str,a['anchors'])) for a in e))
    s['both_right']=sum(all(r['passed'] for r in p if r['seed']==a['seed'] and r['color']!='yellow') for a in e)
    s['both_right_cont']=sum(all(r['continuous'] for r in p if r['seed']==a['seed'] and r['color']!='yellow') for a in e)
    s['holds']=sum(r['continuous'] for r in p)
    s['failed_during_transport']=sum(r['lift'] and not r['carry'] for r in p)
    s['any_low']=sum(not r['continuous'] and r['lift'] and r['carry'] for r in p)
    # Avoid picking the worst step post hoc. All end-of-packet height changes
    # of -10 mm or more during hold, restricted to actual measured-frame decoders.
    checks=[r for r in l if r['c']=='green' and r['ref_is_hand']]
    fall=[r for r in checks if r['down_mm']<=-10]
    s['check']=dict(packets=len(checks),drops=len(fall),layouts=len(set(r['seed'] for r in fall)),
        inherited=sum(r['inherited_mm']<=-10 for r in fall),limited=sum(r['limited'] for r in fall),
        edge_applied=sum(r['edge_applied'] for r in checks),near=sum(r['j3']<-2.782 for r in fall),
        max_correction=max([r['correction_mm'] for r in checks]+[0.]),
        medians={k:float(np.median([r[k] for r in fall])) for k in
            ('residual_mm','inherited_mm','edge_mm','projection_mm','down_mm','projection_max_mm')} if fall else {})
    return s

def main(split,out,follow=False):
    assert split in ('dev','fresh')
    design=read(L/'v054s2_design.json')
    seeds=design[split]
    assert len(seeds)==len(set(seeds))==20 and set(design['dev']).isdisjoint(design['fresh'])
    dev=split=='dev'
    tags=['dev0','dev1','dev_fix'] if dev else ['main']
    if follow:tags+=['follow']
    jobs=[e for tag in tags for e in read(L/('v054s2_'+tag+'.json'))['study'] if e['job']['split']==split]
    groups=['Base','Timing','Full','NoEdge'] if dev else POLICIES+['Base']
    if follow:groups+=['Wrist','Clear']
    assert len(jobs)==len(groups)*2
    data={s:([],[],[]) for s in groups}
    xyz=defaultdict(dict);arms=defaultdict(dict);hashes={};errors={}
    anchor={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for entry,(rows,pos,arm,h,err) in zip(jobs,pool.map(inspect,jobs)):
            j=entry['job'];name=entry['name']
            tag=label(j)
            print(name,tag,flush=True)
            errors[name]=err;hashes[name]=h
            assert j['split']==split and j['seeds']==seeds[10*j['b']:10*(j['b']+1)]
            for i,seed in enumerate(j['seeds']):
                assert seed not in xyz[tag]
                xyz[tag][seed]=pos[:,i];arms[tag][seed]=arm[i]
                ident=(j['anchor'],j['state_sha'],j['fork_sha'],i)
                assert anchor.setdefault(seed,ident)==ident
            for dest,src in zip(data[tag],rows):
                for r in src:dest.append(dict(group=tag,**r))
    paired=['Base','Timing','Full','NoEdge'] if dev else POLICIES
    alignment=[]
    for seed in seeds:
        same=[next(r for r in data[g][0] if r['seed']==seed)['anchors'] for g in groups if g not in ('Base','Wrist','Clear')]
        assert all(a==same[0] for a in same)
        dif=np.max([gap(xyz[g][seed],xyz[h][seed]) for g,h in combinations(paired,2)],axis=(0,2))*1000
        arm_max=max(np.max(abs(arms[g][seed]-arms[h][seed])) for g,h in combinations(paired,2))
        alignment.append(dict(seed=seed,anchors=same[0],t21_mm=float(dif[0]),t25_mm=float(dif[1]),
                              arm_max_diff=float(arm_max),aligned=bool(dif[0]<=1.)))
    valid={r['seed'] for r in alignment if r['aligned']}
    stats={s:summary(data[s]) for s in groups}
    def keyed(s,field,ok):
        return {r['seed']:r[field] for r in data[s][0] if r['seed'] in ok}
    def contrasts(keys,ok):
        if not ok:return {}
        ans={}
        for f in ('passed','continuous','separation','native','placement'):
            ans[f]={a+'-'+b:pair(keyed(a,f,ok),keyed(b,f,ok)) for a,b in keys}
        if not dev and len(keys)==4:holm(list(ans['passed'].values()))
        return ans
    keys=[('Timing','Base'),('Full','Timing'),('Full','NoEdge')] if dev else [('Full',s) for s in POLICIES[:-1]]
    engineering=[('Full','Base')]
    if follow:engineering+=[('Wrist','Base'),('Clear','Wrist'),('Clear','Base'),('Clear','Full'),('Full','Wrist')]
    doc=dict(split=split,groups=stats,alignment=alignment,restore_max=max(errors.values()),n_aligned=len(valid),
        aligned={g:sum(keyed(g,'passed',valid).values()) for g in paired},
        contrasts=contrasts(keys,seeds),aligned_contrasts=contrasts(keys,valid),
        engineering=contrasts(engineering,seeds),digests=hashes,
        audit_sha={p.name:digest(p) for p in [Path('src')/s for s in CORE+['report58.py','score58.py']+(['clearance58.py'] if follow else [])]})
    out.mkdir(parents=True,exist_ok=False)
    for k,key in enumerate(('episodes','pieces','layers')):
        save_table(out/(key+'.csv'),[r for g in groups for r in data[g][k]])
    save_table(out/'alignment.csv',alignment)
    (out/'summary.json').write_text(json.dumps(doc,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
    for s,r in stats.items():
        print(s,*(f'{k}={r[k]}' for k in ('passed','continuous','native','placement','separation','sep_steps','holds')))
    print('aligned',doc['n_aligned'],'restore',doc['restore_max'])
    print('primary',doc['contrasts']['passed'])

def review_forks(out):
    """Audit both replay panels into a new directory, preserving original outputs."""
    import forkaudit58 as first
    import matchaudit58 as second
    observed={read(D/f'v054s2_g{g}_00_fork'/'config.json')['src_hash'] for g in (0,1)}
    source=Path('src/replay58.py')
    dispatch=b"    if j.get('match'):\n        from match58 import run as matched\n        return matched(env,policy,d,j,task)\n"
    import hashlib
    assert hashlib.sha256(source.read_bytes().replace(dispatch,b'')).hexdigest()==first.REPLAY_SHA
    # A fresh replay can use the later dispatcher. The previous hash differs
    # only by this opt-in route to the separate reconstruction experiment.
    assert observed in ({first.REPLAY_SHA},{digest(source)})
    first.REPLAY_SHA=next(iter(observed))
    out.mkdir(parents=True,exist_ok=False)
    first.OUT=second.OUT=out
    second.HERE=out/'matched'
    first.main()
    second.main()

if __name__=='__main__':
    if sys.argv[1]=='fork':review_forks(Path(sys.argv[2]))
    else:main(sys.argv[1],Path(sys.argv[2]),'--follow' in sys.argv)
