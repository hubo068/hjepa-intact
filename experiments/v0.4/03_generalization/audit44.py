"""Offline-only audit of the first episodes. Ignore the auto-reset sample at termination."""
from collections import Counter
import json, argparse
from pathlib import Path
import numpy as np

NAMES=['red','yellow','green']

def audit_grasps(rows,xyz):
    # xyz[0] is the first completed step, row q is the observation before step 5*q+1.
    base=xyz[19,:,2]
    z=(xyz[:,:,2]-base)*1000
    grasps=[]
    for j,x in enumerate(rows):
        if x['stage']!='close' or (j and rows[j-1]['stage']=='close'):continue
        k=j+1
        while k<len(rows) and rows[k]['stage'] in ('close','squeeze','lift','check','carry','observe'):k+=1
        beg,end=5*j,min(5*k,len(z))
        if end<=beg:continue
        heights=z[beg:end]
        c=x['color']
        peaks=heights.max(0)
        obj=int(np.argmax(peaks))
        high=int(np.argmax(heights[:,obj]))
        lifted=bool(peaks[obj]>=20)
        lows=np.flatnonzero(heights[high:,obj]<12)
        fall=int(beg+high+lows[0]+1) if lifted and len(lows) else None
        related=[e for r in rows[j:k+1] for e in r['events'] if e['kind'] in ('grasp','lost_contact')]
        a=x['arm']
        cmds=np.concatenate([np.asarray(row['sent'])[:,7*a+6] for row in rows[j:k]])
        hold=cmds[9:end-beg]
        stable=bool(len(hold) and np.ptp(hold)<1e-5)
        grasps.append(dict(color=NAMES[c],attempt=x['attempt'],begin=beg+1,end=end,
                       peak_mm=np.round(peaks,2).tolist(),highest=NAMES[obj] if lifted else None,
                       peak_step=beg+high+1,slip_step=fall if stable else None,
                       wrong=bool(lifted and obj!=c and peaks[c]<12),
                       jaw=float(hold[0]) if len(hold) else None,held=stable,
                       feedback=[e.get('verdict',e['kind']) for e in related]))
    return grasps

def audit(root):
    assert (root.parent.parent/'logs'/(root.name+'.exit')).read_text().strip()=='0',root
    cfg=json.loads((root/'config.json').read_text())
    results=json.loads((root/'results.json').read_text())
    initial=json.loads((root/'initial.json').read_text())
    rows=[json.loads(x) for x in (root/'trace.jsonl').read_text().splitlines()]
    xyz=np.load(root/'brick_xyz.npy')
    assert len(results)==len(cfg['seeds'])
    for i,r in enumerate(results):
        line=[x for x in rows if x['i']==i]
        assert r['i']==i and r['seed']==cfg['seeds'][i] and r['steps']<=600
        assert r['variant']==cfg['variants'][i] and r['case']==cfg['cases'][i]
        assert [x['q'] for x in line]==list(range((r['steps']+4)//5))
        xx=xyz[:r['steps']-1,i]
        t=np.array([[row['objects'][c+'_brick'][:3] for c in NAMES] for row in line[1:]])
        np.testing.assert_allclose(xx[4::5],t,atol=1e-5)
        events=[(5*x['q'],e) for x in line for e in x['events']]
        r.update(run=root.name,control_hash=cfg['files'].get('control44'),
                 layout=[initial[k][i][:7] for k in sorted(initial)],
                 settled=xx[19].tolist(),
                 grasps=audit_grasps(line,xx),
                 masks=[x['q'] for x in line if 'mask' in x['stress']],
                 events=[dict(step=s,**e) for s,e in events if e['kind']!='advice'],
                 advice=[dict(step=s,color=e['color'],kind=e['stats']['kind'],dz_mm=e['dz']*1000,
                              dx_mm=e['retry_dx']*1000,decision=e['decision'],score=e['stats']['wait_score'],
                              ms=e['stats']['inference_ms']) for s,e in events if e['kind']=='advice'])
        traj=np.concatenate([np.array(x['sent'])[:,[0,1,2,7,8,9]] for x in line])[:r['steps']]
        r['max_axis_mm']=float(abs(np.diff(traj,axis=0)).max()*1000)
        if r['case']=='clean':assert not any(x['stress'] for x in line)
        if r['variant'] in ('rules','original','delay'):assert not r['advice']
        assert all((e['kind']=='carry' and r['variant'] in ('waypoint','both')) or
                   (e['kind']=='recovery' and r['variant'] in ('recovery','both')) for e in r['advice'])
    return results

def paired(rows,u='rules',v='both'):
    def indexed(variant):
        items=[x for x in rows if x['variant']==variant]
        lut={(x['seed'],x['case']):x for x in items}
        assert len(lut)==len(items)
        return lut
    a,b=indexed(u),indexed(v)
    assert a.keys()==b.keys() and a
    def distance(k,what):
        return np.linalg.norm(np.array(a[k][what])[:,:3]-np.array(b[k][what])[:,:3],axis=1).max()*1000
    return dict(n=len(a),first=u,second=v,initial_max_mm=max(distance(k,'layout') for k in a),
                settled_max_mm=max(distance(k,'settled') for k in a),
                gains=[list(k) for k in a if not a[k]['success'] and b[k]['success']],
                losses=[list(k) for k in a if a[k]['success'] and not b[k]['success']],
                step_difference=[b[k]['steps']-a[k]['steps'] for k in a if a[k]['success'] and b[k]['success']])

def report(rows):
    for v in sorted({r['variant'] for r in rows}):
        group=[r for r in rows if r['variant']==v]
        print(v,sum(r['success'] for r in group),'/',len(group))
        for r in group:
            gs=' '.join(g['color'][0]+str(g['attempt'])+':'+str(g['highest'] or '-')[:1]+str(round(max(g['peak_mm'])))+('!' if g['wrong'] else '')+('~' if g['slip_step'] else '') for g in r['grasps'])
            ev=' '.join(e['kind'] for e in r['events'] if e['kind'] in ('out_of_reach','missing','failed_twice','redirect','lost_contact','workspace_reject'))
            print(r['seed'],r['case'],r['steps'],'ok' if r['success'] else '--',gs,ev)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+')
    p.add_argument('--save')
    p.add_argument('--pair',nargs=2)
    args=p.parse_args()
    rows=[r for name in args.runs for r in audit(Path('runs')/name)]
    report(rows)
    summary=paired(rows,*args.pair) if args.pair else None
    if summary:print(summary)
    if args.save:
        with Path(args.save).open('x') as f:json.dump(dict(rows=rows,paired=summary),f,indent=2,allow_nan=False)
