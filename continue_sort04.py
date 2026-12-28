"""Reproduce the official packets then finish the already planned withdrawal, for physics replay only."""
from pathlib import Path
import json
import sys
import numpy as np
from sort04 import Sort

def build(root):
    logged=[json.loads(line) for line in (root/'feedback.jsonl').read_text().splitlines()]
    assert json.loads((root/'official.json').read_text())['reason']=='success'
    ctrl=Sort()
    seq=[]
    for row in logged:
        name,x=ctrl.step(np.array(row['detections'],np.float32),np.array(row['observation'],np.float32))
        assert name==row['stage']
        np.testing.assert_allclose(x,row['sent'],atol=1e-6,rtol=0)
        seq.append(dict(stage=name,sent=row['sent']))
    assert ctrl.queue and len(ctrl.remaining)==len(ctrl.active)
    while ctrl.queue:
        name,x=ctrl.queue.popleft()
        seq.append(dict(stage=name,sent=x.tolist()))
    assert len(seq)<=119
    while len(seq)<119:
        seq.append(dict(stage='home',sent=[seq[-1]['sent'][-1]]*5))
    (root/'continuation.json').write_text(json.dumps(seq,allow_nan=False))
    print('verified',len(logged),'packets, extended to',len(seq))

if __name__=='__main__': build(Path(sys.argv[1]))
