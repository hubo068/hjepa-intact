"""Per-layout audit of the V0.5.1 endpoint-controlled full episodes and designated pickups."""
import csv, json, argparse, hashlib
from itertools import combinations
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from lane51 import DEV,HEADS
from readscore51 import score_run
from study51 import plan,screen,select
OUT=Path('runs/v051_report')
BRICKS=['red_brick','yellow_brick','green_brick']
def load(p):
    return json.loads(Path(p).read_text())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(base,rows):
    p=OUT/base
    p.parent.mkdir(exist_ok=True)
    with p.open('w',encoding='utf8') as f:json.dump(rows,f,indent=1,allow_nan=False)
def table(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        keys=[k for k in rows[0] if all(not isinstance(r.get(k),(dict,list)) for r in rows)]
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
def check(folder,method,seeds):
    root=Path('runs')/folder
    cfg=load(root/'config.json')
    assert Path('logs',folder+'.exit').read_text().strip()=='0'
    assert cfg['method']==method and seeds==cfg['seeds']
    if method not in ('old','line','geometry'):
        path=Path('weights')/(method+'.pt') if '/' in method else Path('weights/v050_skill')/(method+'.pt')
        assert sha(path)==cfg['weights']
    results=load(root/'results.json')
    assert len(results)==len(seeds)
    rr=[[] for s in seeds]
    for r in map(json.loads,(root/'trace.jsonl').open()):
        v=rr[r['i']]
        assert r['q']==len(v)
        v.append(r)
    positions=[]
    for i,(s,out,seq) in enumerate(zip(seeds,results,rr)):
        assert s==out['seed'] and out['i']==i and (out['steps']+4)//5==len(seq)
        assert all(np.isfinite(r['sent']).all() for r in seq)
        positions.append(np.array([seq[4]['objects'][k][:7] for k in BRICKS]))
    return root,results,rr,positions
def settled(groups):
    out=[]
    for seed,pos in groups.items():
        ds,angles=[],[]
        for a,b in combinations(pos,2):
            ds.append(float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).max()*1000))
            x,y=a[:,3:7],b[:,3:7]
            dot=np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
            angles.append(float(np.rad2deg(2*np.arccos(np.clip(abs(dot),0.,1.))).max()))
        mm,deg=max(ds or [0.]),max(angles or [0.])
        out.append(dict(seed=seed,n=len(pos),mm=mm,deg=deg,matched=bool(mm<=.01 and deg<=.01)))
    return out

def bounded():
    rows=[]
    data={}
    groups=defaultdict(list)
    for m in HEADS:
        folder=('v051_bound_' if m=='old' else 'v051_resume_')+m
        root,results,allrows,poses=check(folder,m,DEV)
        for i,(v,seq,pose) in enumerate(zip(results,allrows,poses)):
            groups[v['seed']].append(pose)
            calls=changed=0
            deltas=[]
            why=Counter()
            for r in seq:
                for e in r['events']:
                    why[e['kind']]+=1
                    if e['kind']=='motion':
                        if m!='old':
                            # Sort50 also records the reference line before our batched inference.
                            assert e['axis_mm']==0. and 'actor' not in e
                            continue
                        assert 'actor' in e
                        d=e['axis_mm']
                        calls+=1
                        changed+=d>1e-5
                        deltas.append(d)
                if 'ref' not in r:continue
                cmd=np.asarray(r['sent'])
                ref=np.asarray(r['ref'])
                diff=np.abs(cmd-ref)*1000
                assert not np.any(diff[-1])
                active=np.arange(r['arm']*7,r['arm']*7+3)
                assert not np.any(np.delete(diff,active,axis=1))
                assert diff.max()<=2.00001
                assert np.array(r['raw']).shape==(5,14)
                assert len(r['x'])==149 and r['x'][116+r['color']]==1
                calls+=1
                d=float(diff.max())
                deltas.append(d)
                changed+=int(d>1e-5)
            rows.append(dict(method=m,seed=v['seed'],slot=i,success=int(v['success']),steps=v['steps'],
                             calls=calls,changed=changed,mean_max_mm=float(np.mean(deltas)) if deltas else 0.,
                             max_mm=max(deltas,default=0.),last=seq[-1]['stage'],grasp=why['grasp'],
                             missing=int(why['acquire']==0),out_of_reach=why['out_of_reach'],events=why))
    st=settled(groups)
    assert len(rows)==96 and all(x['n']==8 for x in st)
    keep={x['seed'] for x in st if x['matched']}
    for m in HEADS:
        rr=[r for r in rows if r['method']==m]
        calls=sum(q['calls'] for q in rr)
        data[m]=dict(n=len(rr),wins=sum(q['success'] for q in rr),calls=calls,
                    changes=sum(q['changed'] for q in rr),max_mm=max(q['max_mm'] for q in rr),
                    mean_mm=sum(q['mean_max_mm']*q['calls'] for q in rr)/max(1,calls),
                    mean_steps=float(np.mean([q['steps'] for q in rr])),
                    failures=[q['seed'] for q in rr if not q['success']],
                    matched_wins=sum(q['success'] for q in rr if q['seed'] in keep),matched_n=len(keep))
    save('bounded.json',dict(summary=data,settled=st,rows=rows))
    table('bounded',rows)
    print('BOUND',data,flush=True)

def aggregate(rows):
    groups=defaultdict(list)
    poses=defaultdict(list)
    for r in rows:groups[r['mode']+'_'+r['label']].append(r)
    out={}
    for key,rs in groups.items():
        both=defaultdict(list)
        for r in rs:both[r['seed']].append(r)
        assert all(sorted(v['color'] for v in pair)==[0,2] for pair in both.values())
        def ok(v):return v['success']
        def avg(field):
            a=[r[field] for r in rs if r.get(field) is not None]
            return float(np.mean(a)) if a else None
        def med(field):return float(np.median([r[field] for r in rs]))
        def swapped(r):
            tgt=2-r['color']
            return r['per_color'][('red','yellow','green')[tgt]]['stable'] and sum(x['stable'] for x in r['per_color'].values())==1
        out[key]=dict(n=len(rs),red=sum(ok(v) for v in rs if v['color']==0),
            green=sum(ok(v) for v in rs if v['color']==2),wins=sum(map(ok,rs)),
            both=sum(all(map(ok,v)) for v in both.values()),wrong=sum(v['wrong'] for v in rs),
            multi=sum(v['multi'] for v in rs),slip=sum(v['slip'] for v in rs),
            final=sum(v['success'] and v['held_at_last'] for v in rs),
            swap_wins=sum(swapped(v) for v in rs),near_mm=med('min_mm'),within40=sum(v['min_mm']<=40 for v in rs),
            min_jaw=med('jaw_min'),peak_lift_mm=med('lift_mm'),idle_mm=med('idle_mm'),
            reach_closure_mm=med('reach_closure_mm'),closed=sum(r['jaw_min']<2.3 for r in rs),
            clamp=avg('clamp'),first_mm=avg('direction_first_mm'),direction=avg('direction_rate'),
            direction_mm=avg('direction_mm'),change_mm=avg('change_mm'))
    return out
def picks(tag,prior=False):
    cfg=load('logs/'+tag+'_plan.json')
    assert cfg['selected']==select(tag)['selected'] and cfg['jobs']==plan(tag,cfg['selected'])
    assert not (set(cfg['selected'])&set(map(int,load('cache/v052_sim/metadata.json')['split'])))
    rows=[]
    poses=defaultdict(list)
    for j in cfg['jobs']:
        m=j['method']
        if prior and m.startswith('v052_'):continue
        root,results,traces,ps=check(j['name'],m,j['seeds'])
        scores=score_run(root)
        for r,seq,p in zip(scores,traces,ps):
            assert r['arm']==1 and r['color']==j['color'] and r['steps']==140
            assert r['direction_invalid']==0
            poses[r['seed']].append(p)
            r['label']=m.split('/')[-1].replace('_601','')
            r['clamp']=None
            calls=[t for t in seq if 'raw' in t]
            if m!='geometry':
                assert len(calls)==24 and all(len(t['actual_x'])==149 for t in calls)
                if j['mode']=='free':
                    assert all(np.array_equal(t['requested'],t['warped']) for t in calls)
                r['clamp']=float(np.mean([bool(f) for t in calls for f in t['safety']]))
                if m.startswith('history_'):assert r['change_mm']<.001
            state=np.array([x['obs'] for x in seq])
            r['idle_mm']=float(np.linalg.norm(state[4:,:3]-state[4,:3],axis=1).max()*1000)
            from score51 import _tcp
            hand=_tcp(state[:,7:])
            obj=np.load(root/'centers.npy',mmap_mode='r')[19,r['i'],r['color']]
            r['reach_closure_mm']=float(np.linalg.norm(hand[16]-obj)*1000)
            r['horizontal_closure_mm']=float(np.linalg.norm(hand[16,:2]-obj[:2])*1000)
            r['vertical_closure_mm']=float((hand[16,2]-obj[2])*1000)
            r['terminal_mm']=float(np.linalg.norm(hand[-1]-obj)*1000)
            rows.append(r)
    assert len(rows)==(440 if prior else 720)
    st=settled(poses)
    data=aggregate(rows)
    name='prior' if prior else 'picks'
    save(name+'.json',dict(summary=data,settled=st,rows=rows))
    table(name,rows)
    for key,r in data.items():print(key,r['wins'],r['n'],r['wrong'],round(r['near_mm'],1),r['first_mm'],flush=True)
    print('STARTS',sum(q['matched'] for q in st),len(st))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['bounded','prior','picks'])
    p.add_argument('--tag',default='v051_probe')
    a=p.parse_args()
    if a.stage=='bounded':bounded()
    else:picks(a.tag,a.stage=='prior')
