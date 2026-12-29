"""A10, project root. Audit completed Isaac runs. Never import a simulator or a model."""
from pathlib import Path
import csv,json,hashlib,sys
from collections import Counter, defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from measure57 import read,analyze,first,xyz,COL,sustained,_tcp
from audit53 import exact_flip

L=Path('logs')
D=Path('runs')
OUT=D/'v054_report'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(obj):return json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())
def emit_csv(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for row in rows:w.writerow({k:dump(x) if isinstance(x,(dict,list)) else x for k,x in row.items()})
def plan():
    jobs={}
    for g,lane,num in [(0,'s',11),(1,'s',11),(2,'x',8),(3,'b',9)]:
        for k in range(num):
            key=f'v054{lane}_g{g}_{k:02}'
            j=read(L/(key+'.json'))
            mode=j['mode']
            if mode in ('idle','replay'):panel=mode
            elif mode=='block':panel='single' if k>=3 else 'single_pilot'
            elif mode=='sort':panel={2:'no_memory',7:'memory',8:'three',9:'three',10:'original'}[k]
            elif mode=='fruit':panel={2:'apple345',3:'apple305'}.get(k,'apple')
            else:panel={2:'stale',3:'deep',4:'shallow'}.get(k,'buttons')
            jobs[key+'_'+mode]=(j,panel)
    base=read(L/'v054_study.json')
    for kind in ['single','sort','fruit','button']:
        docs=base['single'] if kind=='single' else read(L/('v054_matrix_'+kind+'.json'))['jobs']
        for spec in docs:
            g=spec['g'];name=f"v054{'ssxb'[g]}_g{g}_{spec['num']:02}_{spec['job']['mode']}"
            assert jobs[name][0]==spec['job'],name
    for tag in ['fruit','sort1','sort2']:
        cfg=read(L/('v054a_'+tag+'_start.json'))
        for spec in cfg['sequence']:
            jobs[spec['name']]=(spec['job'],'fixed_apple' if tag=='fruit' else 'fixed_three')
    return jobs,base

def group(r):
    if r['mode'] in ('idle','replay'):return r['task']
    if r['mode'] in ('sort','block'):return 'mix' if r['network'] else 'geo'
    if r['mode']=='fruit':return 'reuse' if r['transfer'] else 'adapt'
    return 'GPB' if r['expected'][0]==0 else 'BPG'

def skill_checks(r,x,cfg,trace):
    """Secondary checks on the original observations. Neither labels nor commands change."""
    i=r['slot']
    j=cfg['job'];m=x['arm'][:,i];a=r['mode']
    obj={k:x['objects'][:,i,h] for h,k in enumerate(cfg['objects'])}
    if r['reset_at'] is not None:
        # Isaac resets BEFORE exposing the next observation. Keep only the first terminal flag.
        r['stop_reason']='success' if r['native_at']==r['reset_at'] else 'other'
        for key in list(r):
            if key not in ('task','mode','run','slot','seed','panel','method','continued','reset_at','stop_reason',
                           'settled','initial','rot','native_at','network','history','color'):
                r[key]=None
        return
    if a=='button':
        r['contact_rebuilt']=max(r['observed']) if None not in r['observed'] else None
        r['first_step_matches']=r['native_at']==r['contact_rebuilt']
        r['first_key']=bool(r['order'] and r['order'][0]==r['expected'][0])
        r['extra_touch']=bool(r['repeat'])
        r['missed']=sorted(set(r['expected'])-set(r['order']))
        r['peaks_over_1']=sum(z>1 for z in r['peak'])
        from interface57 import score_buttons
        r['contact_events']=[(int(q['index'])+1,q['kind'],int(q['button'])) for q in
             score_buttons(x['force'][:,i],r['expected'],names=(0,1,2))['contact_events']]
        if r['panel']!='stale':
            assert 'contact_history_before_clear' in cfg and r['first_step_matches'],r
    if a=='fruit':
        box=obj['platform_pink']
        rel=Rotation.from_quat(box[:,3:7]).inv().apply(obj['bread'][:,:3]-box[:,:3])
        r['bread_ever']=first((abs(rel[:,0])<.145)&(abs(rel[:,1])<.1)&(rel[:,2]>.001)&(rel[:,2]<.09))
        p=xyz(obj['apple'],.036)
        r['xy_moved_mm']=float(1000*np.linalg.norm(p[-1,:2]-p[19,:2]))
        r['near_final']=bool(abs(r['local'][0])<.118 and abs(r['local'][1])<.078 and .026<r['local'][2]<.080)
        r['tail_peak']=float(np.linalg.norm(obj['apple'][-25:,7:10],axis=1).max())
    if a not in ('block','sort'):return
    # The front verifier runs only on even packet indices. Query 116 observes step 580.
    last={d['c']:dict(d,packet=t['q']) for t in trace for d in t['meta'].get('decisions',[])}
    for piece in r['pieces']:
        c=piece['c'];arm=piece['a']
        anchor=j['policy']['start'][c] if a=='sort' else 0
        at=trace[anchor+4]['meta']
        if a=='sort':at=next(v for v in at['active'] if v['c']==c)
        obj1=obj[COL[c]+'_brick']
        p=xyz(obj1,.020)
        sl=slice(7*arm,7*arm+7)
        gap=np.linalg.norm(_tcp(m[:,sl])-p,axis=1)*1000
        raised=p[:,2]>=p[19,2]+.02
        l=(anchor+4)*5;h=l+115
        height=1000*(p[:,2]-p[19,2])
        near=gap[l:h]<40
        piece['separation_steps']=sum('separation' in t for row in trace[l//5:h//5] for t in row['safe'])
        piece['lift_last_mm']=float(height[h-1])
        piece['lift_peak_near_mm']=float(height[l:h][near].max()) if near.any() else None
        piece['carry_height_mm']=float(height[h+44])
        piece['raised_during_pick']=int(np.sum(near & raised[l:h]))
        piece['raised_during_carry']=int(np.sum((gap[h:h+45]<40)&raised[h:h+45]))
        piece['tail_speed_only']=bool(not piece['stable'] and piece['inside_tail'] and piece['drift_mm']<=5.)
        check=last.get(c,dict(status='absent',reason='no_decision'))
        piece.update(target='goal' in at,cache=at.get('paper_memory',False),recent=at.get('recent_reacquire',False),
                     visual=check['status'],reason=check['reason'],visual_packet=check.get('packet'),
                     final_carry=bool(((gap[h+30:h+45]<40)&raised[h+30:h+45]).all()),
                     uninterrupted=bool(((gap[h-15:h+45]<40)&raised[h-15:h+45]).all()),
                     carry_last_mm=float(gap[h+44]),
                     moved_before_mm=float(1000*np.linalg.norm(p[l-1,:2]-p[19,:2])),
                     pick_mm=float(1000*np.linalg.norm(p[l-1,:2]-np.array(at['pick'][:2]))) if 'pick' in at else None)
        for rad in [35,40,45]:
            held=(gap<rad)&raised
            piece[f'p{rad}']=sustained(held[l:h],15) and sustained(held[h:h+45],15) and piece['stable'] and piece['released']
        assert piece['p40']==piece['strict']
        fails=['target','held','carry','stable','released']
        piece['first_miss']=next((k for k in fails if not piece[k]),'pass')
    for rad in [35,40,45]:
        r[f'pass{rad}']=r['retract'] and all(p[f'p{rad}'] for p in r['pieces'])
    r['pass_continuous']=r['pass_all'] and all(p['uninterrupted'] for p in r['pieces'])
    r['pass_placement']=r['retract'] and all(p['released'] and p['stable'] for p in r['pieces'])

def audit(name,j,panel):
    d=D/name;cfg=read(d/'config.json')
    assert cfg['job']==j and abs(cfg['dt']-1/30)<1.e-7
    rec=list(analyze(name))
    trace=defaultdict(list)
    for t in (json.loads(l) for l in (d/'trace.jsonl').read_text().splitlines()):trace[t['i']].append(t)
    with np.load(d/'state.npz') as src:x={k:src[k] for k in src}
    assert np.isfinite(x['commands']).all()
    for r in rec:
        r.update(method=group(r),panel=panel)
        r['initial']={k:v[r['slot']][:3] for k,v in cfg['initial'].items()}
        r['rot']={k:x['objects'][19,r['slot'],h,3:7].tolist() for h,k in enumerate(cfg['objects'])}
        if r['mode']=='block':r['color']=COL[r['pieces'][0]['c']]
        i=r['slot'];tr=trace[i]
        assert [q['q'] for q in tr]==list(range(j['packets']))
        if panel in ('single','three','original','apple','buttons','fixed_apple','fixed_three'):assert r['history']
        flags=Counter(u for q in tr for step in q['safe'] for u in set(step))
        r['limits']=dict(flags)
        skill_checks(r,x,cfg,tr)
        if panel=='original':
            # Full completion is not an endpoint of the original branch, even when no reset.
            for k in ('pass_all','pieces','retract','held_count','stable_count','fast_check','pass35',
                      'pass40','pass45','pass_continuous','pass_placement','learned_packets','native_recomputed',
                      'limits','safety_steps','latency_ms','timed_packets','history'):
                r.pop(k,None)
    files=['config.json','result.json','trace.jsonl','state.npz']
    if panel.startswith('fixed_'):
        files.append('anchor.json')
        doc=read(d/'anchor.json')
        spec=doc['spec']
        assert max(doc['abs_max'].values())<1e-4 and spec['job']==j
        assert spec['sha']==sha(D/spec['reference']/'state.npz')
    if (d/'model.json').is_file():files+=['model.json']
    if (d/'requested.npy').is_file():files+=['requested.npy']
    timing=x['times'][4:].sum(1)*1000
    batch=dict(name=name,panel=panel,slots=len(rec),steps=j['packets']*5,history='valid' in x,dt=cfg['dt'],
               ms50=float(np.median(timing)),ms95=float(np.percentile(timing,95)),over166=int(sum(timing>1000/6)),
               n=len(timing),hashes={str(d/f):sha(d/f) for f in files},code=cfg['code'],seconds=read(d/'result.json')['time'])
    return rec,batch

def summary(rs):
    sums='native_at reset_at pass_all pass_placement pass35 pass45 pass_continuous fast_check retract apple_pass visible apple_held apple_stable apple_released bread_stray bread_ever near_final all_contact match ordered_proxy first_step_matches first_key overlap extra_touch release'.split()
    out={'n':len(rs),**{k:sum(bool(x.get(k)) for x in rs) for k in sums if any(k in x for x in rs)}}
    for k in ['learned_packets','safety_steps']:
        out[k]=sum(x.get(k) or 0 for x in rs)
    for k in ['error_mm','command_mm','requested_mm','jaw_mae','changed','latency_ms']:
        vals=[x[k] for x in rs if x.get(k)!=None]
        if vals:out['med_'+k]=float(np.median(vals))
    out['flags']=dict(sum((Counter(r.get('limits') or {}) for r in rs),Counter()))
    out['separation_cases']=sum(bool((r.get('limits') or {}).get('separation')) for r in rs)
    out['separation_failures']=sum(bool((r.get('limits') or {}).get('separation')) and not r.get('pass_all') for r in rs)
    pieces=[p for r in rs for p in (r.get('pieces') or [])]
    for c in range(3):
        z=[p for p in pieces if p['c']==c]
        if not z:continue
        out[COL[c]]={k:sum(bool(p[k]) for p in z) for k in 'target held carry final_carry uninterrupted released stable strict speed05 cache recent ever'.split()}
        out[COL[c]].update(n=len(z),first_miss=dict(Counter(p['first_miss'] for p in z)),
            visual=dict(Counter((p['visual']+'_'+str(int(p['stable']))) for p in z)))
    return out

def pairs(rows,panel,arms,metric,roots):
    groups=defaultdict(dict)
    for r in rows:
        if r['panel']!=panel:continue
        key=r['seed'],r.get('color','all')
        assert r['method'] not in groups[key]
        groups[key][r['method']]=r
    assert {k[0] for k in groups}==set(roots)
    assert len(groups)==len(roots)*(2 if panel=='single' else 1)
    a,b=arms
    tab=[]
    for (s,col),g in sorted(groups.items()):
        assert set(g)==set(arms)
        left,right=g[a],g[b]
        p,q=left['settled'],right['settled']
        assert set(p)==set(q)
        dist=max(np.linalg.norm(np.subtract(p[k],q[k]))*1000 for k in p)
        init=max(np.linalg.norm(np.subtract(left['initial'][k],right['initial'][k]))*1000 for k in p)
        rot=max(np.degrees((Rotation.from_quat(left['rot'][k]).inv()*Rotation.from_quat(right['rot'][k])).magnitude()) for k in p)
        tab.append(dict(panel=panel,seed=s,color=col,control=a,candidate=b,metric=metric,
                     x=int(bool(left[metric])),y=int(bool(right[metric])),delta_mm=float(dist),
                     init_mm=float(init),delta_deg=float(rot),
                     control_run=left['run'],candidate_run=right['run'],slot=left['slot']))
    def compare(m):
        if not m:return {}
        bylayout=defaultdict(int)
        for t in m:bylayout[t['seed']]+=t['y']-t['x']
        vals=np.array(list(bylayout.values()))
        rng=np.random.default_rng(540321)
        ci=np.percentile(rng.choice(vals,(20000,len(vals))).sum(1)*100/len(m),[2.5,97.5])
        return dict(n=len(m),layouts=len(vals),control=sum(t['x'] for t in m),candidate=sum(t['y'] for t in m),
               both=sum(t['x']*t['y'] for t in m),gain=sum(t['y']>t['x'] for t in m),
               loss=sum(t['y']<t['x'] for t in m),delta_pp=float(100*vals.sum()/len(m)),ci=ci.tolist(),
               exact=exact_flip(vals),max_mm=max(t['delta_mm'] for t in m),
               max_start_mm=max(t['init_mm'] for t in m),max_deg=max(t['delta_deg'] for t in m))
    nearby={t['seed'] for t in tab if t['delta_mm']>1.}
    return tab,dict(arms=arms,metric=metric,all=compare(tab),
                    within_1mm=compare([t for t in tab if t['seed'] not in nearby]),
                    by_color={c:compare([t for t in tab if t['color']==c]) for c in ['red','green']} if panel=='single' else {})

def main():
    jobs,base=plan()
    rows=[];batches=[]
    partial='--progress' in sys.argv
    for name,(j,panel) in jobs.items():
        if partial and not (L/(name+'.exit')).exists():continue
        records,b=audit(name,j,panel)
        rows.extend(records);batches.append(b)
    groups=defaultdict(list)
    for r in rows:groups[r['panel']+'_'+r['method']].append(r)
    stats={k:summary(rs) for k,rs in sorted(groups.items())}
    for k,s in stats.items():
        print(k,s['n'],{x:s[x] for x in ['reset_at','native_at','pass_all','pass_placement','apple_pass','all_contact','ordered_proxy','first_step_matches'] if x in s})
    print(len(batches),'jobs',len(rows),'slots')
    if partial:return
    assert len(batches)==47 and len(rows)==386,(len(batches),len(rows))
    tabs=[];contrasts={}
    for k,arms,m,roots in [('single',['geo','mix'],'pass_all',base['blocks']),
                    ('three',['geo','mix'],'pass_all',base['blocks']),
                    ('original',['geo','mix'],'native_at',base['blocks'][:10]),
                    ('apple',['reuse','adapt'],'apple_pass',base['fruit']),
                    ('fixed_apple',['reuse','adapt'],'apple_pass',base['fruit']),
                    ('fixed_three',['geo','mix'],'pass_all',base['blocks']),
                    ('buttons',['GPB','BPG'],'ordered_proxy',base['button'])]:
        tab,contrast=pairs(rows,k,arms,m,roots)
        contrasts[k]=contrast;tabs.extend(tab)
    low,high=sorted([contrasts[k]['all'] for k in ['single','three']],key=lambda q:q['exact'])
    low['holm_two']=min(1.,2*low['exact']);high['holm_two']=max(low['holm_two'],high['exact'])
    out=dict(n=len(rows),batches=len(batches),groups=stats,pairs=contrasts)
    print(dump(contrasts))
    if '--check' in sys.argv:
        assert read(OUT/'summary.json')==json.loads(dump(out))
        assert read(OUT/'jobs.json')==json.loads(dump(batches))
        assert [json.loads(t) for t in (OUT/'rollouts.jsonl').read_text().splitlines()]==json.loads(dump(rows))
        print('Verified',len(rows),'rollouts from logs, configurations and states')
        return
    OUT.mkdir(exist_ok=True)
    for fn,val in [('summary',out),('jobs',batches)]:
        with (OUT/(fn+'.json')).open('x') as f:json.dump(val,f,allow_nan=False,ensure_ascii=False,indent=1,default=lambda x:x.item())
    with (OUT/'rollouts.jsonl').open('x') as f:
        for row in rows:print(dump(row),file=f)
    emit_csv(OUT/'rollouts.csv',rows)
    emit_csv(OUT/'pieces.csv',[{**{k:r[k] for k in ['panel','seed','method','run','slot']},**p} for r in rows for p in (r.get('pieces') or [])])
    emit_csv(OUT/'pairs.csv',tabs)
    with (OUT/'inputs.sha256').open('x') as f:
        for b in batches:
            for path,v in b['hashes'].items():print(v,'',path,file=f)
if __name__=='__main__':main()
