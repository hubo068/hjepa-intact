"""Reconstruct the supplement on a clean run volume with prior V054 runs.

Study IDs are write-once. Start one study58.py per GPU, queue prepare, wait
for capture jobs, then queue dev, main, follow, stop (in this order).
The final two conditions were added after reviewing development trajectories.
"""
import json,random,time,sys
from pathlib import Path
from study58 import save,L,put,digest
from queue58 import freeze

REFERENCES=['v054s_g1_08_sort','v054s_g0_09_sort']
BRANCHES=['issued','still_left','minus_edge','anchor','rotation','both','repeat']
FOCUS=[32151236,32286599,33327641,33339227]
FRESH=random.Random(580633).sample(range(46_000_000,48_000_000),20)
MAIN=[
    (2,4,0,'Geo'),(3,4,1,'End'),(0,3,0,'Head'),(1,4,1,'BC'),
    (2,5,1,'Full'),(3,5,0,'BC'),(0,4,1,'Geo'),(1,5,0,'End'),
    (2,6,0,'Base'),(3,6,1,'Head'),(0,5,0,'Full'),(1,6,1,'Base')]
NEXT=[(2,7,'dev',0),(3,7,'dev',1),(0,6,'fresh',0),(1,7,'fresh',1)]

def start(b,match=False):
    ref=REFERENCES[b];d=Path('runs')/ref
    cfg=json.loads((d/'config.json').read_text())
    assert len(cfg['job']['seeds'])==10
    spec=dict(mode='fork',reference=ref,sha256=digest(d/'state.npz'),
              seeds=cfg['job']['seeds'],branches=BRANCHES)
    if match:spec.update(match=True,branches=[k for k in BRANCHES if k!='minus_edge'])
    return spec

def prepare():
    jobs=[start(b) for b in range(2)]
    dev=jobs[0]['seeds']+jobs[1]['seeds']
    assert len(set(dev+FRESH))==40 and set(FOCUS)<=set(dev)
    save(L/'v054s2_design.json',dict(time=time.ctime(),dev=dev,fresh=FRESH,diagnostic=FOCUS,
         screen='All 20 fresh layouts, paired Full-Geo/End/BC/Head, strict primary, exact + Holm. '
                'Secondary 60 consecutive steps. Sensitivity at t21 <= 1 mm.'))
    for b,job in enumerate(jobs):
        put(b,0,job)
        for k,(split,seeds) in enumerate([('dev',job['seeds']),('fresh',FRESH[10*b:10*b+10])]):
            put(2+b,k,dict(mode='capture',seeds=seeds,packets=4,split=split))

def dev():
    freeze('dev0',[(2,2,'dev',0,'Full','base','free')])
    freeze('dev1',[(3,2,'dev',1,'Full','base','free')]+[(b,1,'dev',b,'Full','risk','free') for b in range(2)])
    put(1,2,start(1,True))
    freeze('dev_fix',[(2+b,3,'dev',b,'Full','risk','both') for b in range(2)]+
           [(b,2+b,'dev',b,'Full','risk','both',False) for b in range(2)])

def main():
    freeze('main',[(g,k,'fresh',b,*(['Full','base','free'] if s=='Base' else [s,'risk','both']))
                   for g,k,b,s in MAIN])

def follow():
    assert 'from clearance58 import Controller' in Path('src/bench58.py').read_text()
    freeze('follow',[(g,k+int(clear),split,b,'Full','base','both',True,clear)
                     for clear in (False,True) for g,k,split,b in NEXT])

def stop():
    for g,k,_,_ in NEXT:put(g,k+2,dict(mode='stop'))

if __name__=='__main__':
    {fn.__name__:fn for fn in (prepare,dev,main,follow,stop)}[sys.argv[1]]()
