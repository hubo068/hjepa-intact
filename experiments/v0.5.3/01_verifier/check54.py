"""Verify checkpoint delivery and offline vs deployed replay before releasing any test batch."""
import json,base64,gc,os,hashlib
from pathlib import Path
import numpy as np
from study51 import save,digest
from space53 import tools
def main():
    import torch
    from worker54 import Engine
    from train54 import dataset,read,forward
    from net54 import GROUPS,lookup,world
    meta=read('cache/v053/metadata.json')
    fit=read('runs/v053_fit/summary.json')
    plan=read('logs/v053_plan.json')
    assert digest('logs/v053_plan.json')==meta['plan_sha256']==fit['config']['plan']
    assert digest('weights/v053/verifier_initial.json')==read('logs/v053_collect.json')['verifier']
    assert digest('weights/v053/verifier.json')==read('runs/v053_verifier/adaptation.json')['deploy_sha']
    assert not set(plan['split']['test'])&set(map(int,meta['split']))
    assert digest('src/trial54.py')==read('logs/v053_collect_clock.json')['sha']
    for name,v in fit['metrics'].items():
        assert digest('weights/v053/'+name+'.pt')==v['sha256']
        if 'actor_change' in v:assert (v['actor_change']>0)==name.startswith('Full')
    va=dataset('val',meta)
    d=va[0]
    ids=[]
    for a in (7,10):
        for retr in (0,1):
            allids=np.flatnonzero((d['A']==a)&(d['retry']==retr))
            if not len(allids):continue
            for u in [0,3,a-1,a+5,a+10,a+12,a+15]:
                ids.append(int(allids[d['u'][allids]==u][0]))
    assert len(ids)>=14
    items=[]
    for i in ids:
        run,slot=d['source'][i].split('/')
        q=int(d['q'][i])
        loc=Path('runs')/run
        source=next(r for r in map(json.loads,(loc/'trace.jsonl').open()) if r['q']==q and r['i']==int(slot))
        assert int(d['seed'][i]) in plan['split']['val']
        views=[base64.b64encode((loc/f'{slot}_{q:03}_{k}.jpg').read_bytes()).decode() for k in range(3)]
        items.append(dict(**source['input'],rgb=views))
    record=dict(n=len(items),models={},plan=meta['plan_sha256'],code={k.name:digest(k) for k in Path('src').glob('*54.py')})
    for key in GROUPS:
        eng=Engine(key)
        if key=='Mean':raw=lookup(eng.table,d);delta=None
        else:raw,delta=forward(eng.head,eng.model.control,va)
        off,origin,_=world(d,raw,delta)
        pred=[eng.run(items[j:j+8]) for j in range(0,len(items),8)]
        positions=np.concatenate([x['arm_cmd'] for x in pred])
        shift=np.concatenate([x['origin'] for x in pred])
        diff=np.linalg.norm(tools(positions)[:,:,:3]-tools(off[ids])[:,:,:3],axis=-1)*1000
        gap=np.linalg.norm(shift-origin[ids],axis=-1)*1000
        e=dict(max_mm=float(diff.max()),mean_mm=float(diff.mean()),origin_max_mm=float(gap.max()),sha=eng.sha)
        print('REPLAY',key,e,flush=True)
        assert e['max_mm']<1.0 and e['origin_max_mm']<.05
        record['models'][key]=e
        del eng
        gc.collect()
        torch.cuda.empty_cache()
    save(Path('logs/v053_deploy.json'),record)
if __name__=='__main__':main()
