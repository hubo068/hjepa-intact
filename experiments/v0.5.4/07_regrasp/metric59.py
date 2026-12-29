"""Independent, post-run placement and retry windows. No online policy imports."""
import csv,json
from pathlib import Path
import numpy as np
from measure57 import first,xyz,sustained,_tcp,COL
from interface57 import withdrawal
from study59 import D,L

def read(path):return json.loads(path.read_text())

def events(d):
    cfg=read(d/'config.json')
    j=cfg['job'];n=len(j['seeds'])
    trace=[[] for _ in range(n)]
    for line in (d/'trace.jsonl').read_text().splitlines():
        r=json.loads(line)
        i=r['i']
        assert r['q']==len(trace[i])
        trace[i].append(r)
    assert all(len(v)==118 for v in trace)
    with np.load(d/'state.npz') as archive:data={k:archive[k] for k in archive.files}
    assert not data['done'].any() and all(len(v)==590 and np.isfinite(v).all() for v in data.values())
    return cfg,trace,data

def attempt(held,lo,n,m):
    assert lo>=0 and lo+n+m<=len(held) and n>=15 and m>=15
    return (sustained(held[lo:lo+n],15),sustained(held[lo+n:lo+n+m],15),
            bool(held[lo+n-15:lo+n+m].all()),bool(held[lo+n-15:lo+n+45].all()))

def score(name):
    d=D/name
    assert (L/(name+'.exit')).read_text().strip()=='0'
    cfg,trace,data=events(d)
    j=cfg['job'];episodes=[];pieces=[]
    assert read(d/'starts.json')==[[0,28,56]]*len(trace)
    for i,tr in enumerate(trace):
        seed=j['seeds'][i]
        meta=dict(run=name,seed=seed,slot=i,source=j['source'],sd=j['sd'],split=j['split'],
                  assist=j['assist'],recover=j['recover'],fault=j.get('fault',False))
        arm=data['arm'][:,i]
        objects={k:data['objects'][:,i,r] for r,k in enumerate(cfg['objects'])}
        native=[]
        per=[]
        for c,color in enumerate(COL):
            side=int(c!=1);sl=slice(side*7,side*7+7)
            lo=(4+28*c)*5
            orig=next(v for v in tr[lo//5]['meta']['active'] if v['c']==c)
            target='goal' in orig
            checks=[(r['q'],v) for r in tr for v in r['meta']['checks'] if v['c']==c]
            triggers=[(q,v) for q,v in checks if v['trigger']]
            retry=[(r['q'],v) for r in tr for v in r['meta']['retries'] if v['c']==c]
            assert len(triggers)<=1 and bool(triggers)==bool(retry)
            b=objects[color+'_brick'];p=objects[('pink','yellow','green')[c]+'_paper']
            native.append((np.abs(b[:,:3]-p[:,:3])<[.08,.12,.04]).all(1)&(np.linalg.norm(b[:,7:10],axis=1)<.5))
            center=xyz(b,.020)
            tip=_tcp(arm[:,sl])
            height=1000*(center[:,2]-center[19,2])
            dist=1000*np.linalg.norm(tip-center,axis=1)
            held=(height>=20)&(dist<40)
            drift=1000*np.linalg.norm(b[-25:,None,:3]-b[None,-25:,:3],axis=2).max()
            stable=bool(native[-1][-25:].all() and drift<=5)
            released=bool((arm[-25:,7*side+6]>4.).all() and (dist[-25:]>=40).all())
            start=lo;n=115;m=45;end=lo+160
            why=None;q0=None;seen=False;shift=None
            if retry:
                q0,decision=triggers[0];why=decision['label']
                assert q0==retry[0][0] and why in ('slip','empty')
                assert retry[4][0]==q0+4 and retry[4][1]['k']==4
                n,m,back=retry[0][1]['windows']
                assert n+m+back<=150
                end=5*q0;start=end+20
                seen=retry[4][1]['target'] is not None
                if seen:
                    before=np.asarray(orig['pick'])[:2]
                    after=np.asarray(retry[4][1]['target']['camera'])[:2]
                    shift=float(np.linalg.norm(before-after)*1000)
            assert end<=lo+160
            first_lift=bool(target and sustained(held[lo:min(lo+115,end)],15))
            first_carry=bool(target and sustained(held[lo+115:end],15))
            lift,carry,continuous,fixed=attempt(held,start,n,m)
            valid=bool(seen if retry else target)
            passed=bool(valid and lift and carry and released and stable)
            # Distinguish an air separation from a low block that stays near the hand.
            # Only examine the initially commanded lift and transfer before an intervention.
            times=np.arange(lo+70,end)
            z=height[times];near=dist[times]<40;h=1000*tip[times,2]
            air=near&(z>=20)
            sep=False;dip=False;drop=False;peak=0.;gap=None
            if air.any():
                ix=int(np.argmax(np.where(air,z,-1.e5)))
                peak=float(z[ix])
                fall=np.flatnonzero(z[ix+1:]<20)+ix+1
                if len(fall):
                    a=int(fall[0]);gap=float(dist[times[a]])
                    drop=True
                    sep=bool((~near[a:]).any())
                    dip=bool(near[a] and (h[ix]-h[a])>=10)
            fault=('miss','slip','dip')[(i+c+j.get('offset',0))%3] if j.get('fault') and c!=1 else 'none'
            per.append(dict(**meta,color=color,injection=fault,target=target,first_lift=first_lift,first_carry=first_carry,
                first_complete=bool(not retry and passed),attempted=bool(retry),cause=why,at_q=q0,found=seen,
                shift_mm=shift,action_start=start+1,pick_steps=n,carry_steps=m,
                lift=bool(valid and lift),carry=bool(valid and carry),stable=stable,released=released,passed=passed,
                held_continuous=bool(valid and continuous),held_fixed=bool(valid and fixed),
                retry_lift=bool(retry and seen and lift),retry_carry=bool(retry and seen and lift and carry),
                retry_success=bool(retry and passed),first_fall=drop,first_separated=sep,first_dip=dip,
                peak_mm=peak,fall_gap_mm=gap,drift_mm=float(drift),max_dist_mm=float(dist[start+n-15:start+n].max())))
        pieces+=per
        hit=first(data['success'][:,i])
        assert first(np.logical_and.reduce(native))==hit
        home=bool(withdrawal(arm,cfg['home'][i],tolerance=.05)[-10:].all())
        success=bool(home and all(r['passed'] for r in per))
        minimum=1000*np.linalg.norm(_tcp(arm[:,:7])-_tcp(arm[:,7:]),axis=1)
        count=sum(r['attempted'] for r in per)
        sep=sum('separation' in v for r in tr for v in r['safe'])
        episodes.append(dict(**meta,native=bool(hit),home=home,placement=bool(home and all(r['stable'] and r['released'] for r in per)),
            passed=success,continuous=bool(success and all(r['held_continuous'] for r in per)),
            fixed60=bool(success and all(r['held_fixed'] for r in per)),right=bool(per[0]['passed'] and per[2]['passed']),
            first_only=bool(success and count==0),retried=bool(count),attempts=count,
            with_retry=bool(count and success),sep_steps=sep,min_tcp_mm=float(minimum.min()),separation=bool(sep)))
    return episodes,pieces

def totals(rows,fields):return {f:sum(r[f] for r in rows) for f in fields.split()}

def summary(e,p):
    s=totals(e,'native home placement passed continuous fixed60 right first_only retried attempts with_retry separation sep_steps')
    s.update(n=len(e),min_tcp_mm=min(r['min_tcp_mm'] for r in e))
    for color in list(COL)+['all']:
        z=[r for r in p if color=='all' or r['color']==color]
        s[color]=totals(z,'target first_lift first_carry first_complete attempted found retry_lift retry_carry retry_success lift carry stable released passed held_continuous first_fall first_separated first_dip')
    return s

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        e,p=score(name);s=summary(e,p)
        print(name,{k:s[k] for k in ('native','passed','continuous','first_only','with_retry','sep_steps')},s['all'])
        for r in p:
            if r['attempted'] or r['seed'] in [46914659,46447648] and r['color']=='green':
                print(r['seed'],r['color'],r['injection'],r['cause'],r['at_q'],r['found'],r['lift'],r['carry'],r['passed'])
