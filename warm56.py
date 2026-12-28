"""Preregistered continuity check. Separate actual unbranched runs after fitting."""
from study56 import read,digest,save,LOG,time,os,subprocess,ThreadPoolExecutor,sys,np
from pathlib import Path
from collections import Counter
TAG='v53live'
def plan():
    p=read('logs/v53d_plan.json')
    ids=p['split']['test'][:40]
    jobs=[]
    for j in p['jobs']:
        if j['stage']!='test' or j['seeds'][0] not in ids:continue
        b=ids.index(j['seeds'][0])//10
        for h in range(2):
            label=['INTACT','Obs'][(h+b+(j['A']==10))%2]
            jobs.append(dict(j,source=j['name'],order=[],name=f"{TAG}_{b}_{j['A']}_{label}",
                     system=label,packets=4+2*(j['A']+26)+14,stage='ready'))
    assert len(jobs)==16 and Counter(j['gpu'] for j in jobs)=={i:4 for i in range(4)}
    save(LOG/(TAG+'_plan.json'),dict(jobs=jobs,ids=ids))
    save(LOG/(TAG+'_start.json'),dict(time=time.ctime(),protocol='First 40 test layouts, both speeds. No rewind. Actual execution INTACT vs Obs, seed 601 only. Fixed before test. Compare matched speed and layout; diagnostic subset only.',
        code={n:digest('src/'+n) for n in ('warm56.py','warm56.sh','warmprobe56.py','live56.py','edge56.py','trial56.py','vote56.py','value56.py')}))
def lane(g):
    time.sleep(9*g)
    name=f'{TAG}_lane{g}'
    with (LOG/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/warm56.sh'],env=dict(os.environ,RUN=name,GPU43=str(g),STUDY_TAG=TAG),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
def run():
    for k,v in read(LOG/(TAG+'_start.json'))['code'].items():assert digest('src/'+k)==v
    t=time.monotonic()
    while not (LOG/'v53d_run.exit').exists():
        assert time.monotonic()-t<3*3600
        time.sleep(8)
    assert (LOG/'v53d_run.exit').read_text().strip()=='0'
    time.sleep(8)
    save(LOG/(TAG+'_ready.json'),dict(weights=digest('runs/v53d_fit/summary.json'),time=time.ctime()))
    with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
    audit()
def audit():
    from audit56 import table
    from audit54 import measure
    from audit53 import exact_flip
    from value56 import utility,steps
    from vote56 import Selector
    select=Selector(Path('.'))
    rows=[]
    pairs={}
    p=read(LOG/(TAG+'_plan.json'))
    for j in p['jobs']:
        n=j['name'];d=Path('runs')/n
        assert (LOG/(n+'.exit')).read_text().strip()=='0'
        a=j['A'];g=j['system']
        res=read(d/'results.json');dec=read(d/'decisions.json')
        m,c=[np.load(d/(k+'.npy')) for k in ('measured','centers')]
        orig=read(Path('runs')/j['source']/'results.json')
        assert len(res)==len(dec)==len(orig)==10
        for i,(r,b,old) in enumerate(zip(res,dec,orig)):
            assert r['seed']==b['seed']==old['seed']==j['seeds'][i]
            act=select(b['attempts'][0],b['hidden'],a)[g][0]['action']
            assert act==r['action']==b['action']
            assert r['steps']==(0 if act=='accept' else steps(act,a))
            for att in r['attempts']:
                y=measure(m[:,i],c[:,i],r['color'],att['start'],att['end'])
                assert y['strict']==att['ok'] and y['proxy']==att['truth']
            first=r['attempts'][0];final=r['attempts'][-1]['ok']
            vote=old['votes'][g][0]['action']
            forked=old['first']['ok'] if vote=='accept' else old['branches'][vote]['ok']
            row=dict(run=n,seed=r['seed'],A=a,system=g,case=r['case'],color=r['color'],first=first['ok'],truth=first['truth'],
                     verified=first['pred'],action=act,final=final,steps=r['steps'],mm=r['mm'],utility=utility(final,r['steps'],r['mm']),
                     forked_first=old['first']['ok'],forked_action=vote,forked_ok=forked)
            rows.append(row)
            pairs.setdefault((r['seed'],a),{})[g]=(row,c[19,i].copy())
    assert len(pairs)==80
    summary={}
    for g in ['INTACT','Obs']:
        s=[r for r in rows if r['system']==g]
        summary[g]=dict(n=len(s),first=sum(r['first'] for r in s),final=sum(r['final'] for r in s),retry=sum(r['action']!='accept' for r in s),
            rescued=sum(r['final'] and not r['first'] for r in s),lost=sum(not r['final'] and r['first'] for r in s),
            matched_action=sum(r['action']==r['forked_action'] for r in s),matched_first=sum(r['first']==r['forked_first'] for r in s),
            matched_outcome=sum(r['final']==r['forked_ok'] for r in s),actions=dict(Counter(r['action'] for r in s)),
            **{k:float(np.mean([r[k] for r in s])) for k in ('steps','mm','utility')})
    delta=Counter();gap=[];cmp=[]
    for (seed,a),v in pairs.items():
        (x,l),(y,r)=v['INTACT'],v['Obs']
        gap.append(float(np.linalg.norm(l-r,axis=1).max()*1000))
        delta[seed]+=int(x['final'])-int(y['final'])
        cmp.append([x[k]!=y[k] for k in ('first','action','final')])
    bd=np.random.default_rng(561).choice(list(delta.values()),(20000,len(delta))).mean(1)/2
    summary.update(max_settled_gap_mm=max(gap),changed_first_action_outcome=np.sum(cmp,axis=0).tolist(),
          p=exact_flip(delta.values()),ci=np.quantile(bd,[.025,.975]).tolist())
    out=Path('runs/v53live_report')
    out.mkdir()
    table(out/'episodes.csv',rows)
    save(out/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':{'plan':plan,'run':run,'audit':audit}[sys.argv[1]]()
