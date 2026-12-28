"""Summarize recorded diagnostic feedback. Position samples precede five-action packets."""
import sys
import json
from pathlib import Path
import numpy as np
from audit_grasp04 import PAPERS,aligned

def audit(folder):
    reports=[]
    for path in sorted(folder.glob('result_*.json')):
        result=json.loads(path.read_text())
        seed=result['seed']
        trace=folder/f'layout_{seed}.jsonl'
        rows=[json.loads(line) for line in trace.read_text().splitlines()]
        assert result['queries']==len(rows)==(result['steps']+4)//5
        assert result['terminated'] or result['truncated']
        assert not result['success'] or result['terminated']
        assert all(i==r['index'] for i,r in enumerate(rows))
        cycles=[]
        indices=[r['index'] for r in rows if r['plans']]
        for i,j in zip(indices,indices[1:]+[len(rows)]):
            cycle=rows[i:j]
            pts={}
            for k in PAPERS:
                p=np.array([x['objects'][k][:3] for x in cycle])
                pts[k]=dict(max_rise_mm=round(float(1000*(p[:,2]-p[0,2]).max()),2),
                            last_xyz_mm=(1000*p[-1]).round(2).tolist(),
                            last_visible_sample_aligned=aligned({'object':cycle[-1]['objects']},k))
            tracking=[]
            for plan in cycle[0]['plans']:
                arm=plan['arm']
                for x,y in zip(cycle,cycle[1:]):
                    if '+' in x['stage'] and x['stage'].split('+')[arm]=='align':
                        actual=np.array(y['observation']).reshape(2,7)[arm,:3]
                        target=np.array(x['sent'][-1]).reshape(2,7)[arm,:3]
                        tracking.append(dict(color=plan['color'],q=y['index'],error_mm=round(float(1000*np.linalg.norm(actual-target)),2)))
            cycles.append(dict(start=i,last=j-1,plans=cycle[0]['plans'],positions=pts,alignment_tracking=tracking))
        summary=dict(result=result,cycles=cycles)
        print(seed,result['success'],[(g['start'],[(k,v['max_rise_mm']) for k,v in g['positions'].items()],g['alignment_tracking']) for g in cycles])
        reports.append(summary)
    assert reports
    (folder/'layout_check.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    for folder in sys.argv[1:]: audit(Path(folder))
