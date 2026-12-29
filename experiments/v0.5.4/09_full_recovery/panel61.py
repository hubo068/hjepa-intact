"""Freeze all 100 layout decisions before evaluating fresh branches."""
import sys,csv
from collections import Counter
from pathlib import Path
import numpy as np
from study61 import SEEDS,ACTIONS,TAG,D,FRESH,digest,save
from queue61 import sources,events,read
from value61 import Value61
from stats61 import analyze


def models(folder):
    result={}
    for group in ("obs","intact"):
        for sd in SEEDS:
            key=f"{group}_{sd}"
            path=folder/(key+".npz")
            v=Value61(path)
            assert v.seed==sd and v.group==group
            result[key]=(digest(path),v)
    return result


def policy(e,nets):
    fixed=1 if e['label']=='dip' else 3
    chosen=dict(continue_=0,regrab=2,view=fixed)
    chosen["continue"]=chosen.pop("continue_")
    preds={};zero={}
    for name,(_,v) in nets.items():
        pred=v.predict(e["x"],e["actor"])
        chosen[name]=pred['action']
        preds[name]=pred
        zero[name]=v.predict(e["x"],np.zeros(1024))['action']
    return dict(seed=e['seed'],ctrl_sha=e['ctrl_sha'],q=e['q'],c=e['c'],label=e['label'],
                selected=chosen,predictions=preds,zero=zero)


def freeze(weights,out):
    nets=models(weights)
    decisions={}
    for src,j in sources(('fresh',)):
        for s,e in zip(j["seeds"],events(src)):
            assert str(s) not in decisions
            if e:assert e['seed']==s and e['alarm'] and e['challenge']==[-1,'none']
            decisions[str(s)]=policy(e,nets) if e else None
    assert set(map(int,decisions))==set(FRESH)
    save(out,dict(weights={k:v[0] for k,v in nets.items()},decisions=decisions))
    print('Frozen',len(decisions),'layouts',sum(bool(r) for r in decisions.values()),'first alerts')


def description(data,keys):
    states=[r for r in data if r["event"]]
    out={}
    for key in keys:
        b=[r["branch"][key] for r in states]
        out[key]=dict(n=len(b),**{k:sum(x[k] for x in b) for k in
            ('passed','first_pass','count','home','near','sep_steps','switched')},
            aborts=sum(len(x["aborted"]) for x in b),found=sum(bool(x['found']) for x in b),
            too_close=sum(x['near']>0 for x in b),min_mm=min((x['min_mm'] for x in b),default=None),
            mean_cost=sum(x["cost"] for x in b)/len(b) if b else None)
    return out


def audit(data):
    states=[r for r in data if r['event']]
    def union(r,field):
        return any(r["branch"][a][field] for a in ACTIONS)
    def paired(k1,k0,field):
        d=[int(r['branch'][k1][field])-int(r['branch'][k0][field]) for r in states]
        return dict(wins=d.count(1),losses=d.count(-1),ties=d.count(0))
    x=dict(n=len(data),alerts=len(states),
        statuses=Counter(r['event'].get('truth','legacy') for r in states),
        summary=description(data,ACTIONS+['oldguard']),
        any_case=sum(union(r,'first_pass') for r in states),
        any_episode=sum(union(r,'passed') for r in states),
        guard=paired('regrab','oldguard','passed'))
    return x


def evaluate(weights,lock,root):
    prior=read(lock)
    nets=models(weights)
    assert prior['weights']=={k:v[0] for k,v in nets.items()}
    data=read(root/'episodes.json')
    assert len(data)==len(FRESH) and {r['seed'] for r in data}==set(FRESH)
    rows=[]
    methods=['continue','regrab','view',*nets]
    details={k:dict(actions=Counter(),success=0,piece=0,zero_changes=0,overrides=0,
                    near_layouts=0,near_steps=0,cost=0,switch=0,brier=[],mae=[]) for k in methods}
    exact=[]
    scores=[]
    for r in data:
        seed=r['seed'];snap=prior['decisions'][str(seed)]
        assert bool(snap)==bool(r['event'])
        if snap:
            ev=read(D/r['source']/f"event_{r['slot']}.json")
            assert policy(ev,nets)==snap and r['event']['ctrl_sha']==snap['ctrl_sha']
            exact.append(dict(seed=seed,difference=int(r["branch"]["continue"]["passed"])-int(r["original"]["passed"])))
        for m in methods:
            key=ACTIONS[snap['selected'][m]] if snap else 'shared'
            y=r['branch'][key] if snap else r['original']
            row=dict(seed=seed,method=m,passed=y['passed'],count=y['count'],native=y['native'],
                     home=y['home'],action=key,min_mm=y['min_mm'],near=y['near'],
                     first_pass=y.get('first_pass'),cost=y.get('cost'))
            rows.append(row)
            z=details[m]
            z['near_layouts']+=int(y['near']>0);z['near_steps']+=y['near']
            if not snap:continue
            z['actions'][key]+=1;z['success']+=int(y['passed']);z['piece']+=int(y['first_pass'])
            z['cost']+=y['cost'];z['switch']+=int(y['switched'])
            if m in nets:
                z['zero_changes']+=int(snap['zero'][m]!=snap['selected'][m])
                z['overrides']+=int(snap['selected'][m]!=snap['selected']['view'])
                p=snap['predictions'][m]
                for i,a in enumerate(ACTIONS):
                    b=r['branch'][a]
                    z['brier'].append((p['prob'][i]-b['passed'])**2)
                    z['mae'].append(abs(p['cost'][i]-b['cost']))
    for k,z in details.items():
        for field in ('brier','mae'):z[field]=float(np.mean(z[field])) if z[field] else None
    original=sum(int(r['original']['passed']) for r in data)
    tests=analyze(rows)
    result=dict(primary=tests,details=details,alerts=audit(data),
                restored_continue=dict(original=original,restored=tests['groups']['continue'],
                    changes=Counter(e['difference'] for e in exact)),frozen=digest(lock))
    save(root/'summary.json',result)
    with (root/'panel.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print('primary',tests['groups'],tests['means'])


if __name__=='__main__':
    args=list(map(Path,sys.argv[2:]))
    if sys.argv[1]=='freeze':freeze(*args)
    elif sys.argv[1]=='score':evaluate(*args)
    elif sys.argv[1]=='legacy':save(args[0]/'summary.json',audit(read(args[0]/'episodes.json')))
    else:raise ValueError(sys.argv[1])
