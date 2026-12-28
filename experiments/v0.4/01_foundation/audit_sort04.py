"""Replay logged detections and observations, with no access to the simulation state."""
from pathlib import Path
import sys
import json
import numpy as np
from sort04 import Sort

def replay(path):
    ctrl=Sort()
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    diff=None
    plans=[]
    for i,r in enumerate(rows):
        if i!=r['index']: raise ValueError('index mismatch')
        stage,cmd=ctrl.step(np.asarray(r['detections'],np.float32),np.asarray(r['observation'],np.float32))
        err=float(np.max(np.abs(np.asarray(r['sent'])-cmd)))
        if stage!=r['stage'] or err>1e-6:
            diff=dict(index=i,stage=stage,logged=r['stage'],max_abs_difference=err,
                      proposed=ctrl.events)
            break
        if ctrl.events:
            plans.append(dict(index=i,plans=ctrl.events,visually_placed=list(ctrl.completed)))
    result=dict(source=str(path),queries=len(rows),equal_prefix=len(rows) if diff is None else diff['index'],
                first_difference=diff,matched_plans=plans)
    print(path,result['equal_prefix'],'/',len(rows),diff)
    return result

if __name__=='__main__':
    dest=Path(sys.argv[1])
    results=[replay(Path(x)) for x in sys.argv[2:]]
    dest.write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
