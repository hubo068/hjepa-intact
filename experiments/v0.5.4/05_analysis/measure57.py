"""Independent reconstruction, with terminal and extension scores separated."""
from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from score51 import _tcp
import interface57 as I
COL=('red','yellow','green')
def read(p):return json.loads(Path(p).read_text())
def sustained(v,k):return bool(len(v)>=k and np.convolve(np.asarray(v,int),np.ones(k,int),'valid').max()>=k)
def xyz(v,z):
    return v[:,:3]+Rotation.from_quat(v[:,3:7]).apply([0,0,z])
def first(b):
    ids=np.flatnonzero(b)
    return int(ids[0]+1) if len(ids) else None
def analyze(n):
    d=Path('runs')/n
    assert Path('logs',n+'.exit').read_text().strip()=='0'
    cfg=read(d/'config.json')
    j=cfg['job'];mode=j['mode'];task=cfg['task'];nslots=len(j['seeds'])
    with np.load(d/'state.npz') as z:x={k:z[k] for k in z}
    T=len(x['arm'])
    assert T==5*j['packets'] and x['arm'].shape==x['commands'].shape==(T,nslots,14)
    assert len(x['success'])==T and np.isfinite(x['arm']).all()
    trace=[[] for _ in range(nslots)]
    for line in open(d/'trace.jsonl'):
        r=json.loads(line);trace[r['i']].append(r)
    assert all(len(t)==T//5 for t in trace)
    if 'valid' in x:
        assert x['valid'].shape==(T//5+1,nslots,6)
        assert np.array_equal(x['valid'].sum(2),np.broadcast_to(np.minimum(np.arange(T//5+1)+1,6)[:,None],(T//5+1,nslots)))
    if mode=='replay':requested=np.load(d/'requested.npy')
    for i,s in enumerate(j['seeds']):
        done=first(x['done'][:,i].any(1))
        active=done if done else T
        m=x['arm'][:,i];cmd=x['commands'][:,i]
        objs={k:x['objects'][:,i,l] for l,k in enumerate(cfg['objects'])}
        home=cfg['home'][i]
        retreat=I.withdrawal(m,home,tolerance=.05)
        retract=bool(retreat[-10:].all())
        success=first(x['success'][:active,i])
        ok=bool(done is None)
        rec=dict(run=n,slot=i,seed=s,mode=mode,task=task,reset_at=done,native_at=success,
              continued=bool(j.get('extend')),retract=retract and ok,
              safety_steps=sum(bool(v) for r in trace[i] for v in r['safe']),
              timed_packets=len(trace[i]),history='valid' in x,latency_ms=float(1000*np.median(x['times'][4:].sum(1))),
              settled={k:z[19,:3].tolist() for k,z in objs.items()})
        if mode=='replay':
            # Post-action observed end-effectors against their synchronous commanded values.
            req=requested[i,:active-20];actual=m[20:active];applied=cmd[20:active]
            def err(l,r):
                return float(np.median(np.linalg.norm((l-r).reshape(-1,2,7)[:,:,:3],axis=2))*1000)
            rec.update(episode=trace[i][5]['meta']['episode'],requested_mm=err(actual,req),
                 command_mm=err(actual,applied),clipped_mm=err(req,applied),changed=int(np.any(abs(req-applied)>1e-5,axis=1).sum()),
                 jaw_mae=float(np.mean(abs(actual[:,[6,13]]-applied[:,[6,13]]))))
        if task=='buttons_contact':
            data=x['force'][:active,i]
            rule=j['policy']['orders'][i] if mode=='button' else None
            result=I.score_buttons(data,rule,names=(0,1,2),timestamps=cfg['dt']*np.arange(1,len(data)+1),retracted=retreat[:active])
            assert result['success'] is None
            rec.update(all_contact=result['official'],order=result['contact_order'],match=result['contact_order_ok'],expected=rule,
               release=result['contact_released'],overlap=result['contact_overlap'],repeat=result['repeats'],
               peak=np.max(data,axis=0).tolist(),observed=[first(data[:,k]>1.) for k in range(3)],
               ordered_proxy=bool(ok and result['contact_order_ok'] and not result['contact_overlap'] and result['contact_released'] and retract),
               trigger=None,read_card=None)
            if ok:
                # Compare the native success expression evaluated in the modified sensor branch.
                rec['native_matches']=bool(bool(success)==result['official'])
        elif task=='sort_blocks':
            if mode=='idle':
                yield rec;continue
            if mode=='block':
                cs=[j['policy']['colors'][i]];arms=[j['policy']['arms'][i]];anchors=[0]
            else:
                cs=list(range(3));arms=[1,0,1];anchors=j['policy']['start']
            native=[];pieces=[]
            for c in range(3):
                block=objs[COL[c]+'_brick'];paper=objs[('pink','yellow','green')[c]+'_paper']
                inside=(np.abs(block[:,:3]-paper[:,:3])<[.08,.12,.04]).all(1)
                speed=np.linalg.norm(block[:,7:10],axis=1)
                native.append(inside&(speed<.5))
                if c not in cs:continue
                a=arms[cs.index(c)];anchor=anchors[cs.index(c)]
                lo=(anchor+4)*5;hi=lo+115
                sl=slice(a*7,a*7+7)
                tip=_tcp(m[:,sl])
                center=xyz(block,.020)
                near=np.linalg.norm(tip-center,axis=1)<.040
                held=near&(center[:,2]>=center[19,2]+.020)
                valid=sustained(held[lo:hi],15)
                carry=sustained(held[hi:hi+45],15)
                released=bool((m[-25:,a*7+6]>4.).all() and (~near[-25:]).all())
                speed05=bool((inside[-25:]&(speed[-25:]<.05)).all())
                delta=block[-25:,None,:3]-block[None,-25:,:3]
                drift=float(np.max(np.linalg.norm(delta,axis=-1))*1000)
                stable=bool(native[-1][-25:].all() and drift<=5.)
                strict=bool(ok and valid and carry and stable and released)
                pieces.append(dict(c=c,a=a,held=valid,carry=carry,released=released,stable=stable,strict=strict,
                    speed05=speed05,drift_mm=drift,tail_vmax=float(max(speed[-25:])),inside_tail=bool(inside[-25:].all()),
                    end_offset=(1000*(block[-1,:3]-paper[-1,:3])).round(2).tolist(),
                    travel_mm=float(1000*np.linalg.norm(center[-1,:2]-center[19,:2])),
                    ever=first(native[-1])))
            matched=first(np.all(native,axis=0)[:active-(1 if done else 0)])
            if ok:assert matched==success,(matched,success)
            rec.update(network=j['policy']['net'],pieces=pieces,native_recomputed=matched,
               pass_all=bool(retract and all(k['strict'] for k in pieces)),
               fast_check=bool(ok and retract and all(k['held'] and k['carry'] and k['released'] and k['speed05'] for k in pieces)),
               stable_count=sum(k['stable'] for k in pieces),held_count=sum(k['held'] for k in pieces),
               learned_packets=sum(int(r['meta'].get('use_intact',False))+sum(int(y['use_intact']) for y in r['meta'].get('active',[])) for r in trace[i]))
        elif task=='fruits_to_basket':
            box=objs['platform_pink'];apple=objs['apple']
            p=xyz(apple,.036)
            local=Rotation.from_quat(box[:,3:7]).inv().apply(p-box[:,:3])
            bread=Rotation.from_quat(box[:,3:7]).inv().apply(objs['bread'][:,:3]-box[:,:3])
            inside=(np.abs(local[:,0])<.118)&(abs(local[:,1])<.078)&(local[:,2]>.026)&(local[:,2]<.080)
            stray=(np.abs(bread[:,0])<.145)&(np.abs(bread[:,1])<.10)&(bread[:,2]>.001)&(bread[:,2]<.09)
            state=trace[i][5]['meta'];a=state.get('a',0)
            tips=np.stack([_tcp(m[:,k*7:k*7+7]) for k in (0,1)],1)
            gap=np.linalg.norm(tips-p[:,None,:],axis=2)
            live=(p[:,2]-p[19,2]>.025)&(gap[:,a]<.055)
            held=sustained(live,15)
            speed=np.linalg.norm(apple[:,7:10],axis=1)
            stable=bool((inside[-25:]&(speed[-25:]<.05)).all())
            released=bool((gap[-25:]>.080).all() and (m[-25:,7*a+6]>4).all())
            rec.update(apple_held=held,peak_lift_mm=float((p[:,2].max()-p[19,2])*1000),
                apple_stable=stable,bread_stray=bool(stray[-25:].any()),apple_released=released,local=local[-1].tolist())
            if mode=='fruit':
                rec.update(transfer=j['policy']['transfer'],visible=state['visible'],a=a,
                     error_mm=float(1000*np.linalg.norm(p[19,:2]-state['pick'])) if state['visible'] else None,
                     apple_pass=bool(ok and state['visible'] and held and stable and not rec['bread_stray'] and released and retract))
        yield rec
if __name__=='__main__':
    for n in sys.argv[1:]:
        r=list(analyze(n))
        print(n,len(r),{k:sum(bool(x[k]) for x in r) for k in ('native_at','reset_at','retract','pass_all','apple_pass','apple_held','all_contact','match','ordered_proxy') if k in r[0]})
        for x in r:
            if 'pieces' in x:print(x['slot'],x['learned_packets'],x['native_at'],[''.join(str(int(y[k])) for k in ('held','carry','stable','released')) for y in x['pieces']])
            if x['mode']=='button':print(x['slot'],x['order'],np.round(x['peak'],2))
            if x['mode']=='fruit':print(x['slot'],x['a'],round(x['error_mm'] or 0),x['apple_held'],round(x['peak_lift_mm']),np.round(x['local'],2))
