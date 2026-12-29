"""Read-only per-batch audit. Evaluate the slots at their executed skill times."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation as R
from study51 import digest
from space53 import SCALE,decode
from measure57 import read,first,sustained,xyz,_tcp,COL
from interface57 import withdrawal
from timing58 import starts,stabilize,line,tcp
from pick51 import project

L=Path('logs')
D=Path('runs')
def gap(a,b):return np.linalg.norm(a-b,axis=-1)
def layer(row,cmd,prev,request,j,arm,lock):
    # Audit adaptations in execution order; no per-arm reinterpretation of the projection.
    raw=np.asarray(row['raw']);aligned=np.asarray(row['after_edge'])
    diff=np.asarray(row['edge']['profile_mm'])
    np.testing.assert_allclose(aligned[:,:3]-raw[:,:3],diff*.001,atol=1.e-8)
    assert np.array_equal(raw[:,3:],aligned[:,3:])
    if j['source']=='End':
        np.testing.assert_allclose(line(prev[7:],row['endpoint']),raw,atol=1.e-8)
    if j['source']!='Geo':
        values=np.array(row['normalized'],float).reshape(-1,7)
        if row['u']>=18:values[:,:3]*=.015/SCALE
        expected=decode(values,np.array(row['origin']))
        np.testing.assert_allclose(raw[-len(values):],expected,atol=1e-7)
    if row['u']==14:lock['angles']=prev[10:13]
    if row['u']==18:lock['z']=tcp(prev[7:])[2]
    np.testing.assert_allclose(request,stabilize(aligned if j['edge'] else raw,row['u'],lock,j['fix']),atol=1e-8)
    z=_tcp(raw)[:,2];z0=_tcp(prev[None,7:])[0,2];zarm=_tcp(arm[None,7:])[0,2]
    e=_tcp(aligned)[:,2]
    f=_tcp(request)[:,2]
    c=_tcp(cmd)[:,2]
    return dict(raw_z_mm=float(z[-1]*1000),observed_mm=float(zarm*1000),previous_mm=float(z0*1000),
        origin_mm=float(row['origin'][2]*1000),residual_mm=float(1000*(z[-1]-row['origin'][2])),
        inherited_mm=float(1000*(zarm-z0)),edge_mm=float(1000*(e[-1]-z[-1])) if j['edge'] else 0.,
        correction_mm=float(1000*(f[-1]-(e[-1] if j['edge'] else z[-1]))),
        projection_mm=float(1000*(c[-1]-f[-1])),down_mm=float(1000*(c[-1]-z0)),
        projection_max_mm=float(1000*np.abs(c-f).max()),
        ref_is_hand=j['source']!='Geo' and row['u']>=18,
        edge_applied=int(j['edge'] and (abs(diff)>1e-4).any()),
        constrained=int(np.any(abs(request-(aligned if j['edge'] else raw))>1.e-6)),
        limited=int(np.any(abs(cmd-request)>1e-6)))

def batch(name):
    d=D/name
    assert (L/(name+'.exit')).read_text().strip()=='0'
    cfg=read(d/'config.json')
    j=cfg['job'];n=len(j['seeds'])
    assert j==read(L/(name[:-5]+'.json')) and j['packets']==118 and j['extend']
    assert cfg['joint'][4:6]==['left_arm_joint3','right_arm_joint3']
    model=j['source']
    if model!='Geo':
        m=read(d/'model.json')
        ref=Path('weights')/('v054b' if model=='End' else 'v053')/(model+'_601.pt')
        assert m['source']==model and m['sha']==digest(ref)
    assert max(read(d/'restore.json').values())<=1e-4
    a=D/j['anchor'];assert digest(a/'fork.npz')==j['fork_sha'] and digest(a/'state.npz')==j['state_sha']
    with np.load(d/'state.npz') as data:x={k:data[k] for k in data}
    assert x['commands'].shape==x['arm'].shape==x['request'].shape==(590,n,14)
    assert all(len(t)==590 and np.isfinite(t).all() for t in x.values())
    with np.load(a/'state.npz') as data:
        for k in data.files:assert np.array_equal(data[k],x[k][:20])
    traces=[[] for _ in range(n)]
    for line_ in (d/'trace.jsonl').read_text().splitlines():
        r=json.loads(line_)
        assert r['q']==len(traces[r['i']])
        traces[r['i']].append(r)
    assert all(len(t)==118 for t in traces)
    anchors=read(d/'starts.json')
    episodes=[];pieces=[];layers=[]
    for i,t in enumerate(traces):
        meta=dict(run=name,seed=j['seeds'][i],slot=i,source=model,split=j['split'],timing=j['time'],fix=j['fix'],edge=j['edge'])
        assert np.array_equal(anchors[i],starts(j['time'],t[4]['meta']['dy']))
        m=x['arm'][:,i];cmd=x['commands'][:,i];req=x['request'][:,i]
        done=first(x['done'][:,i].any(1));end=done-1 if done else 590
        event=first(x['success'][:end+int(bool(done)),i])
        obj={k:x['objects'][:,i,z] for z,k in enumerate(cfg['objects'])}
        limits=[[] for _ in range(20)]+[item for row in t[4:] for item in row['safe']]
        assert len(limits)==590
        sep=np.array(['separation' in r for r in limits])
        arms=gap(_tcp(m[:,:7]),_tcp(m[:,7:]))*1000
        positions=x['links'][:,i]
        left,right=[positions[:,[k for k,v in enumerate(cfg['body']) if v.startswith(side+'_arm_gripper_')]] for side in ('left','right')]
        link_gap=gap(left[:,:,None],right[:,None,:]).min((1,2))*1000
        local=[];native=[];ls=[];locks={0:{},2:{}};clearance_steps=0
        for q,row in enumerate(t[4:],4):
            l=q*5
            if l>=end:break
            np.testing.assert_allclose(row['obs'],m[l-1],atol=1e-5)
            out,flags=project(cmd[l-1],req[l:l+5])
            np.testing.assert_allclose(out,cmd[l:l+5],atol=1e-7)
            assert flags==row['safe']
            for r in row['meta']['active']:
                if j.get('clearance') and r['c']!=2 and r['stage'] in ('clear','retreat'):
                    from clearance58 import raise_mm
                    rise=raise_mm((r['u']-39)*5+np.arange(1,6))
                    np.testing.assert_allclose(rise,r['rise_mm'],atol=1e-8)
                    np.testing.assert_allclose(req[l:l+5,7*r['a']+2],np.asarray(r['pre_clearance_z'])+rise*.001,atol=1e-8)
                    clearance_steps+=len(rise)
                else:assert 'rise_mm' not in r
                if 'raw' not in r:continue
                c=r['c'];assert c in (0,2)
                assert q-anchors[i][c]-4==r['u']
                zz=layer(r,cmd[l:l+5,7:],cmd[l-1],req[l:l+5,7:],j,m[l-1],locks[c])
                assert abs(zz['down_mm']-(zz['raw_z_mm']-zz['previous_mm']+zz['edge_mm']+zz['correction_mm']+zz['projection_mm']))<1e-4
                if r['u']>=18:assert abs(zz['origin_mm']-zz['observed_mm'])<.001
                ls.append(dict(**meta,c=COL[c],q=q,u=r['u'],j3=float(x['joints'][l-1,i,5]),
                    joint_request=float(x['joint_target'][l-1,i,5]),**zz))
        for c in range(3):
            aidx=int(c!=1);sl=slice(aidx*7,aidx*7+7)
            b=obj[COL[c]+'_brick'];p=obj[('pink','yellow','green')[c]+'_paper']
            inside=(np.abs(b[:,:3]-p[:,:3])<[.08,.12,.04]).all(1)
            speed=np.linalg.norm(b[:,7:10],axis=1)
            native.append(inside&(speed<.5))
            lo=(anchors[i][c]+4)*5;hi=lo+115
            center=xyz(b,.020)
            dz=1000*(center[:,2]-center[19,2])
            dist=gap(_tcp(m[:,sl]),center)*1000
            near=dist<40
            held=near&(dz>=20)
            use=next(v for v in t[lo//5]['meta']['active'] if v['c']==c)
            target='goal' in use and lo<end
            lift=hi<=end and sustained(held[lo:hi],15)
            carry=hi+45<=end and sustained(held[hi:hi+45],15)
            continuous=hi+45<=end and bool(held[hi-15:hi+45].all())
            drift=float(gap(b[-25:,None,:3],b[None,-25:,:3]).max()*1000) if not done else None
            stable=bool(not done and native[-1][-25:].all() and drift<=5.)
            released=bool(not done and (m[-25:,aidx*7+6]>4).all() and not near[-25:].any())
            window=slice(hi-45,hi)
            lower=x['joints'][window,i,5 if aidx else 4]<-2.782
            zdrop=bool(hi<=end and ((np.maximum.accumulate(dz[window])-dz[window])>=20).any())
            dip=bool(hi<=end and ((np.maximum.accumulate(dz[window])>=20)&(dz[window]<20)).any())
            rec=dict(**meta,color=COL[c],start=anchors[i][c],target=target,lift=lift,carry=carry,
                continuous=continuous,stable=stable,released=released,drift_mm=drift,
                passed=lift and carry and stable and released,sep_pick=int(sep[lo:min(hi,end)].sum()),
                blocked=bool(sep[lo:min(hi,end)].any()),dip=dip,drop20=zdrop,
                j3_near=int(lower.sum()) if hi<=end else None,
                low_final_mm=float(dz[hi-15:hi].min()) if hi<=end else None,
                mm_from_hand=float(dist[hi-15:hi].max()) if hi<=end else None,
                max_target_delta=float(np.max(np.abs(x['joint_target'][window,i,5 if aidx else 4]-x['joints'][window,i,5 if aidx else 4]))) if hi<=end else None,
                approach_gap=float(arms[lo:hi].min()) if hi<=end else None)
            local.append(rec)
        recomputed=first(np.logical_and.reduce(native)[:end])
        if not done:assert recomputed==event
        retract=bool(not done and withdrawal(m,cfg['home'][i],tolerance=.05)[-10:].all())
        strict=bool(retract and all(r['passed'] for r in local))
        more=bool(strict and all(r['continuous'] for r in local))
        if not done:assert len(ls)==23*sum(p['target'] for p in (local[0],local[2]))
        clearance=bool(j.get('clearance'))
        if not done:assert clearance_steps==50*sum(r['target'] for r in local[:2])*clearance
        episodes.append(dict(**meta,clearance=clearance,clearance_steps=clearance_steps,anchors=anchors[i],native=bool(event),first_native=event,reset=done,retract=retract,
           passed=strict,continuous=more,placement=bool(retract and all(r['stable'] and r['released'] for r in local)),
           sep_steps=int(sep[:end].sum()),separation=bool(sep[:end].any()),limits=sum(bool(v) for v in limits[:end]),
           tcp_min_mm=float(arms[:end].min()),link_min_mm=float(link_gap[:end].min()),
           tcp_under105=int((arms[:end]<105.).sum()),tcp_under80=int((arms[:end]<80.).sum()),
           packets=len(ls),edge_packets=sum(r['edge_applied'] for r in ls),
           fixed_packets=sum(r['constrained'] for r in ls),projected_packets=sum(r['limited'] for r in ls)))
        pieces+=local;layers+=ls
    return episodes,pieces,layers

def summarize(e,p,l):
    def totals(rec,keys):return {k:sum(r[k] for r in rec) for k in keys.split()}
    s=totals(e,'passed continuous native placement retract separation sep_steps limits packets edge_packets fixed_packets projected_packets tcp_under105 tcp_under80')
    s.update(n=len(e),resets=sum(bool(r['reset']) for r in e),
        under105=sum(r['tcp_under105']>0 for r in e),under80=sum(r['tcp_under80']>0 for r in e),
        min_link=float(np.median([r['link_min_mm'] for r in e])),min_tcp=float(np.median([r['tcp_min_mm'] for r in e])))
    for c in COL:
        rows=[r for r in p if r['color']==c]
        s[c]=totals(rows,'target lift carry stable released passed continuous blocked sep_pick dip drop20')
        s[c]['near_limit']=sum(bool(r['j3_near']) for r in rows)
    return s

if __name__=='__main__':
    for name in sys.argv[1:]:
        s=summarize(*batch(name))
        print(name,*(f'{k}={s[k]}' for k in ['passed','continuous','native','separation','sep_steps','under105','resets']),s['green'])
