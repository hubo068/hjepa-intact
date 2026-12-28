"""Independently recompute all physical endpoints and costs before any fitting/scoring."""
import json,csv,sys,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from audit54 import measure
from audit55 import loss_metrics
from audit53 import exact_flip
from score51 import _tcp
from study51 import digest,save
import value56
import verifier55

def read(path):return json.loads(Path(path).read_text())
def table(path,rows):
    if not rows:return
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def endpoint(p,ctr,c,start,rc):
    m=measure(p,ctr,c,start,len(p)//5)
    assert m['strict']==rc['ok'] and m['proxy']==rc['truth']
    return m

def audit(j,meta,checkpoints,replicates,selector):
    n=j['name'];d=Path('runs')/n
    assert Path(f'logs/{n}.exit').read_text().strip()=='0'
    cfg=read(d/'config.json')
    assert all(cfg[k]==v for k,v in j.items())
    for k,h in cfg['hashes'].items():
        assert h==digest(Path('src')/k),(n,k,h)
    assert cfg['weights']==digest(f"weights/v053/Full_{j['sd']}.pt")
    assert cfg['norm_sha']==digest('artifacts/v01/norm.json')
    assert cfg['verifier']==digest('weights/v53b/adapted.json')
    verifier=read('weights/v53b/adapted.json')
    a=j['A']; q=a+30
    measured=np.load(d/'measured.npy')
    centers=np.load(d/'centers.npy')
    assert measured.shape==(5*q,10,14) and centers.shape==(5*q,10,3,3)
    res=read(d/'results.json')
    before=read(d/'decisions.json')
    assert len(res)==len(before)==10
    sent=np.empty_like(measured,dtype='float64');sent[:]=np.nan
    for line in (d/'trace.jsonl').open():
        row=json.loads(line)
        if row['key']!='first':break
        if 'sent' in row:
            ix=5*row['q']
            sent[ix:ix+5,row['i']]=row['sent']
    assert np.isfinite(sent).all()
    if j['order']:
        f=d/'fork.npz'
        assert (d/'decisions.json').stat().st_mtime_ns<=f.stat().st_mtime_ns
        with np.load(f) as z:ref={k:z[k] for k in z}
        assert all(any(k.endswith('.'+col) for k in ref) for col in ('joint_position','joint_velocity','root_velocity'))
        assert all('rigid_object.'+c+'_brick.root_pose' in ref for c in ['red','yellow','green'])
        assert len(ref['episode'])==10
        starts=[]
        for i,k in enumerate(j['order']):
            tag=k if k not in j['order'][:i] else 'repeat_'+k
            with np.load(d/(tag+'.npz')) as z:
                assert set(ref)==set(z)
                state={x:z[x] for x in z}
            orig={x:float(abs(state[x]-ref[x]).max()) for x in ref}
            assert orig==read(d/(tag+'_audit.json'))
            cross=max(float(abs(state[x]-starts[0][x]).max()) for x in ref) if starts else 0.
            assert max(max(orig.values()),cross)<=1e-4
            checkpoints.append(dict(run=n,key=tag,state_sha=digest(f),start_sha=digest(d/(tag+'.npz')),
                max_from_source=max(orig.values()),max_vs_first_branch=cross,
                cached_controls=max(v for key,v in orig.items() if '.' not in key),
                joint=max(v for key,v in orig.items() if '.joint_' in key),
                object_pose=max(v for key,v in orig.items() if key.startswith('rigid_object.') and key.endswith('pose')),
                velocity=max(v for key,v in orig.items() if key.endswith('velocity'))))
            starts.append(state)
    arr={}
    for ix,k in enumerate(j['order']):
        key=k if k not in j['order'][:ix] else 'repeat_'+k
        arr[key]=(np.load(d/(key+'_measured.npy')),np.load(d/(key+'_centers.npy')))
    for i,(r,b) in enumerate(zip(res,before)):
        assert r['i']==i and r['seed']==j['seeds'][i] and r['color']==j['colors'][i] and r['case']==j['cases'][i]
        assert len(r['hidden'])==1024 and r['hidden']==b['hidden']
        assert set(b['first'])=={'prob','frames','pred','start','end'} and not b['branches']
        assert all(r['first'][k]==v for k,v in b['first'].items())
        first=r['first'];c=r['color']
        pk=verifier55.predict(verifier,first['frames'])
        assert np.allclose(list(pk.values()),[first['prob'][k] for k in pk],rtol=0,atol=1e-6)
        assert first['pred']==max(pk,key=pk.get)
        if selector:
            assert b['votes']==r['votes']
            replay=selector(b['first'],b['hidden'],a)
            for key,votes in replay.items():
                for x,y in zip(votes,r['votes'][key],strict=True):
                    assert x['sd']==y['sd'] and x['action']==y['action']
                    if x['pred']:
                        for k,v in x['pred'].items():
                            for t in ('p','mm','utility'):assert abs(v[t]-y['pred'][k][t])<1e-5
            assert r['legacy']==r['votes']['Legacy'][0]['action'] and r['veto']==r['votes']['Veto'][0]['action']
        p=measured[:,i];ctr=centers[:,i]
        m=endpoint(p,ctr,c,4,first)
        loss=loss_metrics(p,ctr,c,sent[:,i],4,q)
        t=5*(4+a+4)-1
        gap=_tcp(p[t:t+1,7:].astype(float))[0]-ctr[t,c]
        row=dict(run=n,i=i,seed=r['seed'],A=a,case=r['case'],color=c,edge=j['edge'],truth=m['proxy'],
                 pred=first['pred'],ok=m['strict'],legacy=r['legacy'],veto=r['veto'],
                 conflict=(r['legacy']=='accept')!=(first['pred']=='held'),
                 preclose_mm=float(np.linalg.norm(gap[:2])*1000),preclose_z_mm=float(gap[2]*1000),
                 peak_mm=m['peak_lift_mm'],last_mm=m['last_lift_mm'],wrong=m['wrong'],
                 lift=r['branches'].get('lift',{}).get('ok'),relocate=r['branches'].get('relocate',{}).get('ok'),
                 search=r['branches'].get('search',{}).get('ok'),**loss)
        for k in range(3):
            for h,t0 in enumerate('xyz'):row[f'{k}{t0}']=float(ctr[19,k,h])
        meta.append(row)
        for key,(pm,cm) in arr.items():
            rep=key.startswith('repeat_')
            k=key.removeprefix('repeat_')
            obs=(r['repeat'] if rep else r['branches'])[k]
            assert len(pm)==len(cm)==obs['steps']==value56.steps(k,a)
            endpoint(np.concatenate([p[:20],pm[:,i]]),np.concatenate([ctr[:20],cm[:,i]]),c,4 if k=='lift' else 18,obs)
            h=_tcp(np.concatenate([p[-1:,7:],pm[:,i,7:]]))
            assert abs(float(np.linalg.norm(np.diff(h,axis=0),axis=1).sum()*1000)-obs['mm'])<.01
            if rep:
                ori=r['branches'][k]
                delta=(cm[:,i,c]-arr[k][1][:,i,c])*1000
                replicates.append(dict(run=n,i=i,seed=r['seed'],A=a,case=r['case'],first=m['strict'],action=k,
                   ok=ori['ok'],repeat_ok=obs['ok'],changed=ori['ok']!=obs['ok'],mm_diff=abs(ori['mm']-obs['mm']),
                   object_first_diff_mm=float(np.linalg.norm(delta[0])),object_final_diff_mm=float(np.linalg.norm(delta[-1]))))
    return res

def edge_pairs(meta,part):
    groups=defaultdict(dict)
    for r in meta:groups[r['seed'],r['A']][r['edge']]=r
    pairs=[]
    for (s,a),x in groups.items():
        if part=='dev':continue
        raw,adj=x[False],x[True]
        assert all(raw[k]==adj[k] for k in ('color','case','A','seed'))
        xyz=lambda r:np.array([[r[f'{k}{h}'] for h in 'xyz'] for k in range(3)])
        pairs.append(dict(seed=s,A=a,case=raw['case'],color=raw['color'],
             settled_diff_mm=float(np.linalg.norm(xyz(raw)-xyz(adj),axis=1).max()*1000),
             before=raw['ok'],after=adj['ok'],before_mm=raw['preclose_mm'],after_mm=adj['preclose_mm']))
    result={}
    for case in ['all']+sorted({r['case'] for r in pairs}):
        sub=[r for r in pairs if case=='all' or r['case']==case]
        if not sub:continue
        delta=defaultdict(int)
        for r in sub:delta[r['seed']]+=int(r['after'])-int(r['before'])
        arr=np.array(list(delta.values()),float)/2
        bd=np.random.default_rng(561).choice(arr,(20000,len(arr))).mean(1)
        result[case]=dict(n=len(sub),before=sum(r['before'] for r in sub),after=sum(r['after'] for r in sub),
          gain=sum(r['after'] and not r['before'] for r in sub),loss=sum(r['before'] and not r['after'] for r in sub),
          p=exact_flip(delta.values()),ci=np.quantile(bd,[.025,.975]).tolist(),
          preclose_mm=[float(np.median([r[z+'_mm'] for r in sub])) for z in ('before','after')],
          max_settled_diff_mm=max(r['settled_diff_mm'] for r in sub))
    return pairs,result

def main(part):
    from vote56 import Selector
    selector=Selector(Path('.')) if part=='test' else None
    plan=read('logs/v53d_plan.json')
    stages={'dev':['dev'],'pilot':['pilot'],'test':['test','raw']}[part]
    out=Path('runs')/('v53d_report' if part=='test' else 'v53d_'+part+'_report')
    meta=[];cr=[];rep=[];rows=[]
    for j in plan['jobs']:
        if j['stage'] not in stages:continue
        rs=audit(j,meta,cr,rep,selector if j['stage']=='test' else None)
        if j['stage']!='raw':rows.extend(rs)
    if part!='pilot':
        ss=sum([plan['split'][p] for p in (['train','val'] if part=='dev' else ['test'])],[])
        assert len(rows)==2*len(ss) and {(s,a) for s in ss for a in (7,10)}=={(r['seed'],r['A']) for r in rows}
        for r in rows:assert r['seed'] in plan['split'][r['split']] and len(r['branches'])==3
    pairs,edge=edge_pairs(meta,part)
    out.mkdir(exist_ok=False)
    table(out/'first.csv',meta);table(out/'pairs.csv',pairs)
    table(out/'checkpoints.csv',cr);table(out/'repeats.csv',rep)
    stage=[r for r in meta if r['edge']]
    stat=dict(n=len(rows),max_restore=max(r['max_from_source'] for r in cr),
         max_between=max(r['max_vs_first_branch'] for r in cr),repeat_n=len(rep),repeat_changed=sum(r['changed'] for r in rep),
         repeat_max_mm=max([r['object_first_diff_mm'] for r in rep] or [0]),edge=edge,
         by_case={})
    for case in ['all']+sorted({r['case'] for r in stage}):
        g=[r for r in stage if r['case']==case or case=='all']
        stat['by_case'][case]=dict(n=len(g),**{k:sum(r[k] for r in g) for k in ('ok','wrong','strict_drop','unforced_loss','conflict','lift','relocate','search')},
           false_accept=sum(not r['ok'] and r['pred']=='held' for r in g),false_reject=sum(r['ok'] and r['pred']!='held' for r in g))
    save(out/'audit.json',stat)
    print(part,stat['n'],stat['max_restore'],stat['max_between'],len(rep),stat['repeat_changed'],stat['by_case']['all'],edge.get('all'),flush=True)
    dest=Path('cache/v53d')
    dest.mkdir(exist_ok=True)
    with (dest/(part+'.jsonl')).open('x') as f:
        for r in rows:print(json.dumps(r,allow_nan=False),file=f)
if __name__=='__main__':main(sys.argv[1])
