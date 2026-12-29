"""Recompute the paired selections locally from archived result tables alone."""
import csv,json,sys
from pathlib import Path
from collections import Counter
from stats61 import analyze,METHODS

ACTIONS=('continue','relift','regrab','view','pose','switch')


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def require(ok,*ctx):
    if not ok:raise ValueError(ctx)


def verify(root,lock):
    episodes=read(root/'episodes.json')
    d=read(lock)['decisions']
    summary=read(root/'summary.json')
    with (root/'panel.csv').open(encoding='utf-8') as f:lines=list(csv.DictReader(f))
    table={(int(x['seed']),x['method']):x for x in lines}
    require(len(d)==len(episodes)==len({r['seed'] for r in episodes})==100,'100 layouts')
    require(len(table)==len(lines)==900,'panel not complete')
    rows=[]
    triggered=0
    for r in episodes:
        s=r['seed'];snap=d[str(s)]
        require(bool(r['event'])==bool(snap) and r['split']=='fresh' and r['injected'] is None,s)
        if snap:
            triggered+=1
            require(snap['ctrl_sha']==r['event']['ctrl_sha'] and r['event']['alarm'],s,'causal state')
            require(set(r['branch'])==set(ACTIONS)|{'oldguard'},s,'candidate set')
            for a,b in r['branch'].items():
                require(b['key']==a and b['seed']==s and b['slot']==r['slot'] and
                        b['error']<=1.e-4 and b['parent']==r['source'],s,a,'state')
                require(b['q']==snap['q'] and b['c']==snap['c'],s,a,'clock')
                decision=b['choices'][0]
                require(decision['first'] and decision['action']==(2 if a=='oldguard' else ACTIONS.index(a)),s,a)
                require(all(item['action']==(1 if item['label']=='dip' else 3)
                            for item in b['choices'][1:]),s,'downstream')
                require(b['first_pass']==b['pieces'][b['c']]['passed'],s,'piece')
        for m in METHODS:
            row=table[s,m]
            act='shared'
            if snap:
                fixed={'regrab':2,'continue':0,'view':1 if snap['label']=='dip' else 3}
                if m in fixed:i=fixed[m]
                else:
                    p=snap['predictions'][m]
                    u=[p['prob'][k]+.2*p['piece'][k]+.1*p['count'][k]/3-.1*p['cost'][k]/180 for k in range(6)]
                    require(max(abs(v-w) for v,w in zip(u,p['utility']))<1.e-10,s,m,'utility')
                    i=max(range(6),key=u.__getitem__)
                    require(i==p['action'],s,m,'prediction')
                require(i==snap['selected'][m],s,m,'choice')
                act=ACTIONS[i]
            b=r['branch'][act] if snap else r['original']
            good=sum(x['released'] and x['stable'] for x in b['pieces'])
            ok=good==3 and b['home']
            require(act==row['action'] and good==b['count']==int(row['count']) and
                    ok==b['passed'] and str(ok)==row['passed'],s,m,'outcome')
            rows.append(dict(seed=s,method=m,passed=ok))
    stat=analyze(rows)
    require(stat==summary['primary'],'paired results')
    return dict(layouts=len(episodes),triggered=triggered,physical_branches=7*triggered,
                decisions=len(rows),groups=stat['groups'],verified=True)


if __name__=='__main__':print(json.dumps(verify(*map(Path,sys.argv[1:]))))
