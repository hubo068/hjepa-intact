"""Build a separate, unscored physics replay with opening and clearance before step 600."""
from pathlib import Path
import sys,json
import numpy as np
from audit_cross43 import read
from moves43 import path
from audit_grasp04 import aligned,PAPERS

def extend(root):
    official=json.loads((root/'result.json').read_text())
    assert official['success'] and official['seed']==43
    recorded=read(root)
    seq=[dict(stage=r['stage'],sent=r['cmd']) for r in recorded]
    # The scoring step may be inside a packet. Its remaining commands were already issued.
    assert len(seq)==(official['steps']+4)//5 and seq[-1]['stage'] in ('pause','lower','open')
    arm=recorded[-1]['arm']
    last=np.array(seq[-1]['sent'][-1]).reshape(2,7)
    opened=last[arm].copy()
    opened[-1]=4.5
    high=opened.copy()
    high[2]+=.033
    extra=path(last[arm],[('open',10,opened),('wait',5,opened),('clear',15,high)])
    for i in range(0,len(extra),5):
        x=np.tile(last,(5,1,1))
        x[:,arm]=np.stack([v for _,v in extra[i:i+5]])
        seq.append(dict(stage=extra[i][0],sent=x.reshape(5,14).tolist()))
    assert len(seq)<=119
    while len(seq)<119:seq.append(dict(stage='wait',sent=5*[seq[-1]['sent'][-1]]))
    (root/'continuation.json').write_text(json.dumps(seq,allow_nan=False))
    print('replay length',len(seq)*5)

def check(root):
    d=json.loads((root/'extended.json').read_text())
    rows=d['rows']
    src=root.parent/d['source']
    count=json.loads((src/'result.json').read_text())['steps']
    flags=[r['matched'] for r in rows]
    ee=np.array([r['ee'] for r in rows])
    source=np.array([r['obs'] for r in read(src)]).reshape(-1,2,7)
    delta=np.linalg.norm(ee[4:count-1:5,:,:3]-source[1:,:,:3],axis=-1)
    tail=rows[-10:]
    spread={k:float(np.linalg.norm(np.ptp(np.array([r['object'][k][:3] for r in tail]),axis=0))*1000) for k in PAPERS}
    contact=float(np.max([r['contact'] for r in tail]))
    aligned_count=sum(all(aligned(r,k) for k in PAPERS) for r in tail)
    result=dict(source=d['source'],original_steps=count,first_matched=flags.index(True)+1 if any(flags) else None,
           n=len(rows),all_since_cutoff=all(flags[count-1:]),matched_last10=aligned_count,
           tail_span_mm=spread,max_tail_newtons=contact,grip_at_cutoff=ee[count-1,:,6].tolist(),
           grip_final=ee[-1,:,6].tolist(),max_tracking_difference_mm=float(delta.max()*1000))
    result['released']=bool(ee[-10:,:,6].min()>4 and contact<1 and aligned_count==10 and max(spread.values())<2)
    (root/'closeout_check.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)

if __name__=='__main__':
    {'extend':extend,'check':check}[sys.argv[1]](Path(sys.argv[2]))
