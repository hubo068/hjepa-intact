"""Write-once schedules. Sample layouts independently of all previous development panels."""
import os,sys,time,random,subprocess,json
from pathlib import Path
from study51 import digest,save
L=Path('logs')
D=Path('runs')
FRESH=random.Random(590817).sample(range(50_000_000,54_000_000),40)
CONDITIONS=[('Geo',0)]+[(s,sd) for sd in [601,602,603] for s in ['Full','BC','Head','End']]
def lane(g):return f'v054c_g{g}'
def name(g,k,mode='sort'):return f'{lane(g)}_{k:02d}_{mode}'
def publish(g,k,request):
    save(L/f'{lane(g)}_{k:02d}.json',request)

def launch(g):
    assert 0<=g<4
    tag=lane(g)
    save(L/(tag+'_start.json'),dict(time=time.ctime(),gpu=g,num=10,task='sort_blocks',
         code={f.name:digest(f) for f in Path('src').glob('*59.*') if f.is_file()}))
    with (L/(tag+'.launcher')).open('x') as log:
        subprocess.run(['bash','src/launch59.sh'],env=dict(os.environ,GPU43=str(g),RUN=tag),
                       check=True,stdout=log,stderr=subprocess.STDOUT)

def capture(b):
    return name(2+b%2,b//2,'capture')

def prepare():
    old=json.loads((L/'v054s2_design.json').read_text())
    assert len(set(FRESH))==40 and not set(FRESH)&set(old['dev']+old['fresh'])
    save(L/'v054c_plan.json',dict(time=time.ctime(),fresh=FRESH,methods=CONDITIONS,
        focus=[46914659,46447648],anchors=[0,28,56],packets=118,
        primary='V054 strict success with valid retry windows counted. Also report pre-retry and continuous holds. All layouts.',
        family='Full minus Geo/End/BC/Head. Average seeds per layout, exact sign-flips over layouts plus Holm, 20k layout bootstrap CIs. No seed pseudo-replication.',
        aligned='Objects t21 maximum pairwise XYZ spread across 13 conditions <= 1mm. Secondary only.',
        scope='No blind data, no new training on evaluation decisions. One common geometric retry per colour subject to the remaining 590-step budget.'))
    for b in range(4):
        publish(2+b%2,b//2,dict(mode='capture',seeds=FRESH[10*b:10*b+10],packets=4,split='fresh'))

def job(anchor,source,sd,split,**opts):
    assert (L/(anchor+'.exit')).read_text().strip()=='0'
    d=D/anchor
    spec=json.loads((d/'config.json').read_text())
    return dict(mode='sort',packets=118,extend=True,source=source,sd=sd,time='base',fix='both',
        edge=True,clearance=True,split=split,seeds=spec['job']['seeds'],anchor=anchor,
        fork_sha=digest(d/'fork.npz'),state_sha=digest(d/'state.npz'),**opts)

def freeze(tag,items):
    study=[dict(name=name(g,k),gpu=g,k=k,job=j) for g,k,j in items]
    assert len({r['name'] for r in study})==len(study)
    assert all(not (L/f'{lane(g)}_{k:02d}.json').exists() for g,k,_ in items)
    save(L/('v054c_'+tag+'.json'),dict(study=study,time=time.ctime(),
         code={p.name:digest(p) for p in Path('src').glob('*59.*') if p.is_file()}))
    for g,k,j in items:publish(g,k,j)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:launch(int(sys.argv[1]))
