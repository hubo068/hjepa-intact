"""Freeze only image-derived pick and place XY. Never export object states or expert trajectories."""
import json
import sys
from pathlib import Path

def freeze(folder):
    targets={}
    for line in (folder/'trace.jsonl').read_text().splitlines():
        for e in json.loads(line)['events']:
            if e['kind']=='plan' and not e['inject'] and e['attempt']==1:
                targets[e['leg']]={k:e[k] for k in ['pick','dest']}
    if set(targets)!={'red','green','yellow'}: raise ValueError(targets)
    (folder/'targets.json').write_text(json.dumps(targets,indent=2,allow_nan=False)+'\n')
    print(targets)

if __name__=='__main__':freeze(Path(sys.argv[1]))
