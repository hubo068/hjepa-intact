"""Check how each actor event translated to the commands sent to Isaac."""
from pathlib import Path
import json
import numpy as np
from worker44 import readout
from control44 import arc
from protocol44 import settings

def verify(folder):
    rows=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
    results=json.loads((folder/'results.json').read_text())
    info=[]
    for i,r in enumerate(results):
        line=[x for x in rows if x['i']==i]
        for j,x in enumerate(line):
            for e in x['events']:
                if e['kind']!='advice':continue
                s=e['stats']
                np.testing.assert_equal(np.shape(s['actor_raw']),(5,14))
                res=readout(s['kind'],s['current_xyz_jaw'],s['active_world_xyz_jaw'],s['target'][:3])
                for key in ('dz','retry_dx','decision'):assert e[key]==res[key]
                item=dict(group='novel' if i>=6 else 'known',variant=r['variant'],seed=r['seed'],case=r['case'],
                          step=j*5,kind=s['kind'],dz_mm=e['dz']*1e3,decision=e['decision'],
                          retry_dx_mm=e['retry_dx']*1e3,wait_score=s['wait_score'])
                if s['kind']=='carry':
                    a=s['arm']
                    k=j
                    while k<len(line) and line[k]['stage']=='carry':k+=1
                    T=min((k-j)*5,r['steps']-5*j)
                    actual=np.concatenate([np.array(y['sent']) for y in line[j:k]])[:T,a*7:(a+1)*7]
                    start=np.array(s['start'])
                    end=np.array(s['target'])
                    matches=[n for n in range(max(20,5*((T+4)//5)),81,5) if
                             np.allclose(arc(start,end,n,e['dz'])[:T],actual,rtol=0,atol=1e-9)]
                    assert len(matches)==1,(r,j,T,matches)
                    n=matches[0]
                    delta=actual[:,2]-arc(start,end,n,0.)[:T,2]
                    item['max_applied_mm']=float(abs(delta).max()*1000)
                    item['whole_packet_ends_changed']=int((abs(delta[4::5])>1e-7).sum())
                    item['executed']=T
                    item['planned']=n
                else:
                    wait=e['decision']=='wait'
                    if wait:assert x['stage']=='observe'
                    nxt=j+int(wait)
                    applied=False
                    if nxt<len(line):
                        for v in line[nxt]['events']:
                            if v['kind']=='reacquired':
                                assert abs(v['dx']-e['retry_dx'])<1e-10
                                chosen=next(v for v in line[nxt]['events'] if v['kind']=='plan')
                                offset=chosen['pick'][0]-v['point'][0]-e['retry_dx']
                                assert min(abs(offset),abs(offset+.003))<1e-8
                                applied=True
                    item['applied']=applied
                info.append(item)
    return info

if __name__=='__main__':
    info=[v for k in ('waypoint','recovery','both') for v in verify(Path('runs')/('v044_fixed_'+k))]
    for group in ['novel','known']:
        sub=[x for x in info if x['group']==group]
        c=[x for x in sub if x['kind']=='carry']
        r=[x for x in sub if x['kind']=='recovery']
        def stats(vals):
            return np.round(np.percentile(vals,[0,50,100]),3) if vals else None
        print(group,'carry',len(c),'dz',stats([x['dz_mm'] for x in c]),
              'endpoints',sum(x['whole_packet_ends_changed'] for x in c),'recovery',len(r),
              'wait',sum(x['decision']=='wait' for x in r),'applied',sum(x['applied'] for x in r),
              'dx',stats([x['retry_dx_mm'] for x in r]),'score',stats([x['wait_score'] for x in r]))
    Path('runs/v044_report/signals.json').write_text(json.dumps(info,indent=2,allow_nan=False))
