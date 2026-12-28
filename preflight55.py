"""Exercise direct-camera commands, shadow features and motion primitives before the new trials."""
import numpy as np, json, base64, hashlib
from pathlib import Path
import torch
from trial55 import relift,transit,reset_move,decide,_tcp
from worker55 import Paired
from study51 import save
def check():
    src=Path('runs/v053_demo_Geo_0')
    rows=[x for x in map(json.loads,(src/'trace.jsonl').open()) if x['q']==26 and x['i']<2]
    assert len(rows)==2
    items=[dict(**x['input'],rgb=[base64.b64encode((src/f"{x['i']}_{x['q']:03}_{k}.jpg").read_bytes()).decode() for k in range(3)]) for x in rows]
    seq={}
    for x in rows:
        last=np.asarray(x['sent'][-1])
        for key,path,n in (('relocate',reset_move(last,last,'relocate'),14),('lift',relift(last),10),
                           ('search',reset_move(last,last,'search'),14),('carry',transit(last,False),10),
                           ('low',transit(last,True),10)):
            assert path.shape==(n,5,7) and np.isfinite(path).all()
            if key in ('carry','low','lift'):assert np.max(np.abs(path[:,:,6]-last[13]))<1.e-6
            seq[key]=_tcp(path[-1])[-1].tolist()
    groups={}
    ref=[]
    for g,sd in [('Develop',601),('Head',602),('BC',603),('Mean',601)]:
        eng=Paired(g,sd)
        cmd=eng.run(items)
        shadow=eng.run([dict(x,shadow=True) for x in items])
        ref.append(np.asarray(shadow['hidden']))
        assert np.asarray(cmd['arm_cmd']).shape==(2,5,7) and ref[-1].shape==(2,1024)
        np.testing.assert_allclose(cmd['origin'],[x['target'] for x in items])
        groups[g]=dict(sd=sd,digest=eng.sha,shadow=shadow['refsha'])
        del eng
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    diff=float(np.abs(np.stack(ref)-ref[0]).max())
    assert diff<1.e-5
    print('REFERENCE',diff)
    save(Path('logs/v53b_preflight.json'),dict(max_reference_delta=diff,groups=groups,paths=seq))
if __name__=='__main__':check()
