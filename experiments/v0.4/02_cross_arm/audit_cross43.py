"""Post-hoc verification of RGB decisions and the official environment's 5-step traces."""
import json,sys
from pathlib import Path
import numpy as np
from actor43 import Transformer,DIMS,RPY,TAU,shape_block
from sort04 import COLORS

def read(p):
    return [json.loads(t) for t in (p/'trace.jsonl').read_text().splitlines()]

def validate(p):
    result=json.loads((p/'result.json').read_text())
    rows=read(p)
    assert len(rows)==result['queries']==(result['steps']+4)//5
    assert result['terminated'] or result['truncated']
    assert not result['success'] or result['terminated']
    assert [r['q'] for r in rows]==list(range(len(rows)))
    assert all((p/f'q{i:03}_{k}.jpg').stat().st_size>1000 for i in range(len(rows)) for k in range(3))
    cmd=np.array([r['cmd'] for r in rows])
    ref=np.array([r['ref'] for r in rows])
    obs=np.array([r['obs'] for r in rows])
    assert cmd.shape==ref.shape==(len(rows),5,14)
    assert np.isfinite(cmd).all() and np.isfinite(obs).all()
    np.testing.assert_array_equal(cmd[:,-1],ref[:,-1])
    np.testing.assert_array_equal(cmd[:,:,RPY],ref[:,:,RPY])
    endpoint=Transformer('endpoint')
    line=[]; velocity=np.zeros(8); start=obs[0,DIMS].copy()
    start[6:]=np.clip(start[6:],0,5.717175)
    for i,r in enumerate(rows):
        q,_=endpoint.step([],obs[i],ref[i])
        line.append(q)
        expected=q.copy()
        if result['method']=='geometry':
            expected=ref[i]
        elif result['method']=='intact':
            actor=np.array(r['stats']['actor_xyz_jaw'])
            expected[:,DIMS]=shape_block(start,velocity,q[:,DIMS],actor)
            velocity=expected[-1,DIMS]-expected[-2,DIMS]
            start=expected[-1,DIMS]
        np.testing.assert_allclose(cmd[i],expected,rtol=0,atol=1e-7)
    gap=np.abs(cmd-np.array(line))
    effects=np.linalg.norm(gap[:,:,DIMS[:6]].reshape(len(rows),5,2,3),axis=-1).max(axis=(1,2))*1000
    track=1000*np.linalg.norm((obs[1:,DIMS[:6]]-cmd[:-1,-1,DIMS[:6]]).reshape(-1,2,3),axis=-1).max(1)
    events=[]
    for i,r in enumerate(rows):
        for e in r['events']:
            if e['kind']=='acquire':continue
            v=dict(q=i,**e)
            if e['kind']=='grasp':
                key=e['color']+'_brick'
                v['rise_mm']=round(float(1000*(r['objects'][key][2]-rows[4]['objects'][key][2])),2)
                v['max_other_rise_mm']=round(max(1000*(r['objects'][k+'_brick'][2]-rows[4]['objects'][k+'_brick'][2]) for k in COLORS if k!=e['color']),2)
                v['matches']=bool((v['rise_mm']>35)==(e['verdict']=='loaded'))
            events.append(v)
    speed=np.diff(np.vstack([obs[0,DIMS],cmd[:,:,DIMS].reshape(-1,8)]),axis=0)
    summary=dict(run=p.name,**result,track_p95_mm=float(np.percentile(track,95)),track_max_mm=float(track.max()),
                 changed_over_01mm=int(np.sum(effects>.1)),changed_over_001mm=int(np.sum(effects>.01)),
                 interior_max_mm=float(effects.max()),interior_axis_max_mm=float(gap[:,:,DIMS[:6]].max()*1000),
                 xyz_max_step_mm=float(abs(speed[:,:6]).max()*1000),xyz_max_second_diff_mm=float(abs(np.diff(speed[:,:6],axis=0)).max()*1000),
                 inference_median_ms=float(np.median([r['stats']['transform_ms'] for r in rows[1:]])),
                 events=events)
    if result['method']=='intact':
        for k in ('raw_end_axis_mae_mm','refined_end_axis_mae_mm'):
            summary[k]=float(np.mean([r['stats'][k] for r in rows]))
    print(p.name,result['success'],result['steps'],'P95',round(summary['track_p95_mm'],2),'ms',round(summary['inference_median_ms'],2),
          'changed',summary['changed_over_01mm'],'max mm',round(summary['interior_max_mm'],3),
          [(e['q'],e['leg'],e['verdict'],e['rise_mm']) for e in events if e['kind']=='grasp'])
    (p/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return ref,summary

if __name__=='__main__':
    a=None
    for folder in sys.argv[1:]:
        b,s=validate(Path(folder))
        if a is None:a=b
        if s.get('targets'):
            n=min(len(a),len(b))
            print('max |reference difference| vs first over',n,'packets',float(np.max(np.abs(a[:n]-b[:n]))))
