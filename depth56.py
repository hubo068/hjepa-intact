"""Predeclared focused confirmation. New layouts, constant magnitude and target settings."""
from pathlib import Path
from study56 import study53,LOG,read,digest,save,os,sys,random,time,subprocess,np,ThreadPoolExecutor
TAG='v53edge'
SOURCES=random.Random(560901).sample(range(26000000,30000000),4000)
def scan(core,env,gpu):
    study53.SOURCES=SOURCES
    study53.collect(core,env,gpu,TAG)
def build():
    old=read(LOG/'v53d_plan.json')
    scans=[read(LOG/f'{TAG}_scan{g}.json') for g in range(4)]
    ids=sum([sc['chosen'][:10] for sc in scans],[])
    assert len(set(ids))==40 and not set(ids).intersection(sum(old['split'].values(),[]))
    for s in scans:assert s['chosen'][:10]==[r['seed'] for r in s['candidates'] if study53.eligible(np.array(r['points']))][:10]
    rng=random.Random(560902)
    rng.shuffle(ids)
    jobs=[]
    for g,j in enumerate(old['jobs'][:4]):
        v='feedback' if g<2 else 'depth'
        jobs.append(dict(j,name=f'{TAG}_pilot_{g}',variant=v,edge=True,order=[],stage='ready'))
    for b in range(4):
        seeds=ids[10*b:10*b+10]
        rows=[]
        for i in range(10):
            delta=[[17,0,9],[-17,0,9],[0,17,9],[0,-17,9]][(10*b+i)%4]
            rows.append((delta,2*((i+b)%2)))
        rng.shuffle(rows)
        # Alternate colour across the two copies of the same shift axis.
        for i,(delta,_) in enumerate(rows):
            axis=[[17,0,9],[-17,0,9],[0,17,9],[0,-17,9]].index(delta)
            rows[i]=(delta,2*((b+axis+sum(x[0]==delta for x in rows[:i]))%2))
        for k,A in enumerate((7,10)):
            for v,variant in enumerate(('raw','feedback','depth')):
                rank=(v+b+2*k)%3
                jobs.append(dict(name=f'{TAG}_{variant}_{b}_{A}',sd=601+b%2,label='Joint',variant=variant,
                    split='fresh',gpu=(b+k+rank)%4,rank=k*3+rank,A=A,edge=variant!='raw',stage='ready',
                    seeds=seeds,bias=[x[0] for x in rows],colors=[x[1] for x in rows],cases=['edge']*10,
                    deltas=[[0.,0.]]*10,grip=[0.]*10,order=[]))
    jobs[4:]=sorted(jobs[4:],key=lambda j:j['rank'])
    for i in range(4):assert sum(j['gpu']==i for j in jobs)==7
    return dict(jobs=jobs,ids=ids)
def lane(g):
    time.sleep(g*9)
    name=f'{TAG}_lane{g}'
    with (LOG/(name+'.launcher')).open('x') as l:
        subprocess.run(['bash','src/depth56.sh'],env=dict(os.environ,GPU43=str(g),STUDY_TAG=TAG,RUN=name,RESTART56=TAG),
                      stdout=l,stderr=subprocess.STDOUT,check=True)
def run():
    save(LOG/(TAG+'_start.json'),dict(time=time.ctime(),sources=SOURCES,
        plan='40 new layouts, first ten eligible per GPU. 17 mm lateral +9 mm vertical. A7/A10, same actor within layout (20 layouts with 601,20 with 602). Raw vs feedback vs supplemental depth at u=A+4 (XY correction >=10mm and gap>8mm, up to 2.8mm). First strict pass and separation. Hold all else constant. Four old pilot jobs separate. No retraining.',
        code={k:digest('src/'+k) for k in ['depth56.py','depth56.sh','probeedge56.py','edgeplus56.py','trial56.py','edge56.py']}))
    while not (LOG/'v53live_run.exit').exists():
        if list(LOG.glob('v53live_lane?.error')):raise RuntimeError('live stage failed')
        time.sleep(8)
    assert (LOG/'v53live_run.exit').read_text().strip()=='0'
    time.sleep(8)
    save(LOG/(TAG+'_ready.json'),dict(time=time.ctime()))
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(lane,g) for g in range(4)]
        for i in range(600):
            if all((LOG/f'{TAG}_scan{g}.json').is_file() for g in range(4)):break
            if any(f.done() for f in fs):raise RuntimeError('scan failed')
            time.sleep(2)
        save(LOG/(TAG+'_plan.json'),build())
        print('START',time.ctime(),flush=True)
        for f in fs:f.result()
    report()
def report():
    from audit56 import audit,table
    from audit53 import exact_flip,holm
    from collections import defaultdict
    rows=[]
    for j in read(LOG/(TAG+'_plan.json'))['jobs']:
        latest=[]
        audit(j,latest,[],[],None)
        depth=np.zeros(10)
        for line in (Path('runs')/j['name']/'trace.jsonl').open():
            r=__import__('json').loads(line)
            depth[r['i']]=max(depth[r['i']],r.get('edge',{}).get('added_depth_mm',0.))
        for i,r in enumerate(latest):
            rows.append(dict(**r,sd=j['sd'],split=j['split'],variant=j['variant'],extra_mm=float(depth[i])))
    summary={}
    for subset in ('fresh','pilot'):
        section={}
        for v in ['raw','feedback','depth']:
            rs=[r for r in rows if r['split']==subset and r['variant']==v]
            if not rs:continue
            section[v]=dict(n=len(rs),ok=sum(r['ok'] for r in rs),drop=sum(r['strict_drop'] for r in rs),
              separated=sum(r['unforced_loss'] for r in rs),triggered=sum(r['extra_mm']>0 for r in rs),
              before_z=float(np.median([r['preclose_z_mm'] for r in rs])),
              by_sd={str(sd):sum(r['ok'] for r in rs if r['sd']==sd) for sd in [601,602]})
        summary[subset]=section
    f={(r['seed'],r['A'],r['variant']):r for r in rows if r['split']=='fresh'}
    assert len(f)==240
    summary['contrasts']={}
    for x,y in [('feedback','raw'),('depth','feedback'),('depth','raw')]:
        gain=loss=gap=0;delta=defaultdict(int)
        for (s,a,v),r in f.items():
            if v!=x:continue
            w=f[s,a,y]
            assert r['color']==w['color'] and r['sd']==w['sd']
            diff=int(r['ok'])-int(w['ok'])
            delta[s]+=diff
            gain+=int(diff>0);loss+=int(diff<0)
            gap=max(gap,max(abs(w[str(c)+axis]-r[str(c)+axis]) for c in range(3) for axis in 'xyz'))
        vals=np.array(list(delta.values()))/2.
        ci=np.quantile(np.random.default_rng(560902).choice(vals,(20000,40)).mean(1),[.025,.975]).tolist()
        summary['contrasts'][x+'-'+y]=dict(gain=gain,loss=loss,p=exact_flip(delta.values()),max_settled_axis_mm=1000*gap,ci=ci)
    out=Path('runs/v53edge_report');out.mkdir()
    table(out/'episodes.csv',rows)
    save(out/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':(report if 'report' in sys.argv else run)()
