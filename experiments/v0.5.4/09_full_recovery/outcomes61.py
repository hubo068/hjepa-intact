"""Offline-only physical scoring and provenance audit. No simulator labels for decisions."""
from collections import Counter,defaultdict
import sys,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from queue61 import sources,events
from labels60 import final,read
from study61 import D,L,TAG,DEV,FRESH,ACTIONS,save,digest
from measure57 import _tcp
from obscheck59 import reference
from interface57 import withdrawal
from actions60 import features
from pick51 import project
from live61 import Live61

COL=("red","yellow","green")
PAP=("pink","yellow","green")


def endpoint(arm,objects,names,home,owners):
    assert len(arm)>=25 and len(arm)==len(objects)
    pieces=[]
    native=np.ones(len(arm),dtype=bool)
    for c,a in enumerate(owners):
        block=objects[:,names.index(COL[c]+'_brick')]
        paper=objects[:,names.index(PAP[c]+'_paper')]
        native&=(np.abs(block[:,:3]-paper[:,:3])<[.08,.12,.04]).all(1)&(np.linalg.norm(block[:,7:10],axis=1)<.5)
        pieces.append(final(block,paper,arm[:,7*a:7*a+7]))
    home_ok=bool(withdrawal(arm,home,tolerance=.05)[-10:].all())
    gap=np.linalg.norm(_tcp(arm[:,:7])-_tcp(arm[:,7:]),axis=1)*1000
    count=sum(int(p['passed']) for p in pieces)
    return dict(pieces=pieces,home=home_ok,passed=home_ok and count==3,count=count,
                min_mm=float(gap.min()),near=int((gap<105).sum()),native=bool(native.any()))


def logs(path):
    out=defaultdict(list)
    with path.open() as f:
        for line in f:
            row=json.loads(line)
            out[row['i']].append(row)
    return out


def baseline(src,j):
    root=D/src
    cfg=read(root/'config.json')
    assert cfg['job']==j and not j['recover'] and j['source']=='Full' and j['sd']==601
    assert max(read(root/'restore.json').values())<=1e-4
    assert digest('weights/v053/Full_601.pt')==read(root/'model.json')['sha']
    assert (L/(src+'.exit')).read_text().strip()=='0'
    tr=logs(root/'trace.jsonl')
    cases=events(src)
    with np.load(root/'state.npz') as data:z={k:data[k] for k in ('objects','arm','commands','request','done','success')}
    assert len(z['done'])==590 and not z['done'].any()
    for i,r in enumerate(cases):
        seed=j['seeds'][i];t=tr[i]
        assert [v['q'] for v in t]==list(range(118))
        marked=[(v['q'],w) for v in t for w in v['meta']['choices'] if w['first']]
        assert len(marked)==int(bool(r))
        arm=z['arm'][:,i];objects=z['objects'][:,i]
        score=endpoint(arm,objects,cfg['objects'],cfg['home'][i],[1,0,1])
        assert score['native']==bool(z['success'][:,i].any())
        tags=[v['meta']['challenge'] for v in t if 'challenge' in v['meta']]
        if j['split']=='fresh':
            assert not tags
            risk=[]
            for c in range(3):
                goal=next(a for a in t[4+28*c]['meta']['active'] if a['c']==c)
                if 'goal' not in goal:continue
                risk.extend(v['q'] for v in t for w in v['meta']['checks'] if w['c']==c and w['u']>=23
                            and (w['recover'] or w['label']=='dip'))
            assert (min(risk) if risk else None)==(r['q'] if r else None)
        meta=dict(seed=seed,source=src,slot=i,split=j['split'],injected=tags[0] if tags else None,
                  original=score,event=None)
        if r is not None:
            q=r['q'];c=r['c'];step=5*q
            assert marked[0][0]==q and marked[0][1]['action']==0
            assert r['seed']==seed and r['slot']==i and r['feature_q']==(-1 if c==1 else 26+28*c)<q
            before=arm[step-1]
            ctrl,clock,last,state,_,_,ev=Live61.resume(root,r,None)
            np.testing.assert_array_equal(last,z['commands'][step-1,i])
            np.testing.assert_allclose(state,before,atol=1e-6)
            assert clock==q and len(ctrl.history[0])==q+1 and np.array_equal(ctrl.codes[0,c],ev['actor'])
            assert all(ev[k]==r[k] for k in ('c','label','alarm','actor','goal','u','feature_q'))
            assert r['u']==q-4-28*c and bool(np.any(r['actor']))==(c!=1)
            checks=[w for v in t[:q+1] for w in v['meta']['checks'] if w['c']==c]
            assert checks[-1]['label']==r['label']
            expected=features(c,r['u'],checks,before,r['goal'])
            np.testing.assert_allclose(expected,r['x'],atol=1e-6)
            b=objects[:,cfg['objects'].index(COL[c]+'_brick')]
            truth=reference(arm[:step],b[:step],c,q,28*c)['truth']
            meta['event']=dict(q=q,c=c,truth=truth,label=r['label'],alarm=r['alarm'],ctrl_sha=r['ctrl_sha'],phy_sha=r['phy_sha'])
            prev_gap=np.linalg.norm(_tcp(arm[:step,:7])-_tcp(arm[:step,7:]),axis=1)*1000
            meta['prefix']=dict(min_mm=float(prev_gap.min()),near=int((prev_gap<105).sum()),
                                native=bool(z['success'][:step,i].any()))
        yield meta


def branch(entry):
    job=entry['job']
    d=D/entry['name']
    assert (L/(d.name+'.exit')).read_text().strip()=='0'
    cfg=read(d/'config.json')
    assert cfg['job']==job==read(L/(d.name[:-5]+'.json'))
    assert cfg['weight']==digest('weights/v053/Full_601.pt')
    code=read(d/'code61.json')
    for n in ['live61.py','guard61.py','retry61.py','finish61.py','adaptive61.py','refine61.py']:
        assert code[n]==digest('src/'+n),n
    with np.load(d/'fork.npz') as f:
        for i,r in enumerate(job['cases']):
            if not r:continue
            source=D/r['parent']
            assert r['slot']==i and r['seed']==job['seeds'][i]
            assert r['ctrl_sha']==digest(source/f'control_{i}.pkl')
            assert r['phy_sha']==digest(source/f'physical_{i}.npz')
            with np.load(source/f'physical_{i}.npz') as original:
                assert set(f.files)==set(original.files)
                for k in f.files:np.testing.assert_array_equal(f[k][i],original[k])
    for spec in job['variants']:
        key=spec['name']
        err=max(read(d/(key+'_restore.json')).values())
        assert err<=1e-4
        tr=logs(d/(key+'.jsonl'))
        with np.load(d/(key+'_roll.npz')) as a:
            z={k:a[k] for k in ('arm','objects','commands','request','done')}
        assert not z['done'].any()
        for i,r in enumerate(job['cases']):
            if not r:continue
            t=tr[i]
            assert [v['q'] for v in t]==list(range(r['q'],118))
            end=5*len(t);c=r['c']
            arm=z['arm'][:end,i]
            assert len(arm)+5*r['q']==590
            src=D/r['parent']
            orig=read(src/'config.json')
            assert orig['objects']==cfg['objects']
            _,_,last,state,_,_,ev=Live61.resume(src,r,None)
            commands=z['commands'][:end,i]
            requests=z['request'][:end,i]
            hits=0;changed=0;abort=set()
            for k,v in enumerate(t):
                np.testing.assert_allclose(v['obs'],arm[5*k-1] if k else state,atol=1e-6)
                check,safe=project(commands[k*5-1] if k else last,requests[k*5:k*5+5])
                np.testing.assert_allclose(check,commands[k*5:k*5+5],rtol=0,atol=1e-8)
                assert safe==v['safe']
                hits+=sum('separation' in row for row in safe)
                g=v['meta']['guard'];changed+=int(g['changed'])
                if g['aborted']:abort.add(g['c'])
            decisions=[a for v in t for a in v['meta']['choices']]
            assert decisions[0]==dict(c=c,action=spec['action'],label=ev['label'],first=True)
            assert len({a['c'] for a in decisions})==len(decisions)
            assert all(not a['first'] and a['action']==(1 if a['label']=='dip' else 3) for a in decisions[1:])
            moves=[m for v in t for m in v['meta']['moves'] if m['c']==c]
            assert all(m['choice']==spec['action'] for m in moves) and moves
            owner=[1,0,1]
            owner[c]=moves[-1]['arm']
            score=endpoint(arm,z['objects'][:end,i],cfg['objects'],orig['home'][i],owner)
            retry=[a for v in t for a in v['meta']['retries'] if a['c']==c and a['k']==4]
            assert len(retry)==int(spec['action']>=2)
            yield dict(seed=r['seed'],key=key,source=d.name,slot=i,parent=r['parent'],
                    c=c,q=r['q'],cost=moves[-1]['cost'],switched=moves[-1]['switched'],error=err,
                    first_pass=score['pieces'][c]['passed'],found=bool(retry[0]['target']) if retry else None,
                    choices=decisions,sep_steps=hits,adjusted=changed,aborted=sorted(abort),**score)


def gather(split,root):
    entries=read(L/f'{TAG}_{split}.json')['jobs']
    out={}
    if split!='legacy':
        for source,j in sources(('train','val') if split=='dev' else ('fresh',)):
            for r in baseline(source,j):out[r['seed']]=r
        assert set(out)==set(DEV if split=='dev' else FRESH)
    else:
        for g in range(4):
            src=f'v054e_legacy{g}'
            for i,r in enumerate(events(src)):
                if r:out[r['seed']]=dict(seed=r['seed'],source=src,slot=i,split='legacy',
                    event=dict(c=r['c'],q=r['q'],label=r['label'],alarm=True))
        assert len(out)==12
    for j in entries:
        for row in branch(j):
            r=out[row['seed']]
            assert row['parent']==r['source'] and row['slot']==r['slot']
            assert row['c']==r['event']['c'] and row['q']==r['event']['q']
            if split!='legacy':
                row['min_mm']=min(row['min_mm'],r['prefix']['min_mm'])
                row['near']+=r['prefix']['near']
                row['native']|=r['prefix']['native']
            assert row['key'] not in r.setdefault('branch',{})
            r['branch'][row['key']]=row
    training=[]
    for s,r in sorted(out.items()):
        b=r.get('branch',{})
        if not r['event']:
            assert not b
            continue
        assert set(b)==set(ACTIONS+([] if split=='dev' else ['oldguard']))
        if split=='dev':
            e=read(D/r['source']/f"event_{r['slot']}.json")
            training.append(dict(id=r['source']+'_'+str(r['slot']),seed=s,split=r['split'],x=e['x'],actor=e['actor'],
               **{k:[int(b[a][v]) for a in ACTIONS] for k,v in
                  [('success','passed'),('piece','first_pass'),('count','count'),('cost','cost')]}))
    root.mkdir(exist_ok=False)
    save(root/'episodes.json',list(out.values()))
    if training:
        with (root/'trainval.jsonl').open('x') as f:
            for r in training:print(json.dumps(r,allow_nan=False),file=f)
    print(split,len(out),sum(bool(r['event']) for r in out.values()),'all branches verified')


if __name__=='__main__':gather(sys.argv[1],Path(sys.argv[2]))
