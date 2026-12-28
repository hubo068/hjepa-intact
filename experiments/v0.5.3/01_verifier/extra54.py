"""Secondary mechanistic checks on locked data. No modification of decisions."""
from pathlib import Path
import numpy as np,cv2
from collections import Counter
from transfer54 import read,observed,BASE
import verifier54 as V
from score51 import _tcp
from study51 import digest
from audit54 import OUT,save_rows
import json
def longcheck(j,base=Path('.')):
    rd=base/'runs'/j['name']
    c,m=[np.load(rd/f'{k}.npy') for k in ('centers','measured')]
    log=[[] for _ in range(10)]
    for r in map(json.loads,(rd/'trace.jsonl').open()):log[r['i']].append(r)
    for r in read(rd/'results.json'):
        i=r['i'];col=r['color'];case=r['case']
        p=c[:,i,col]
        h=_tcp(m[:,i,7:])
        gap=np.linalg.norm(h-p,axis=1)*1000
        height=(p[:,2]-p[19,2])*1000
        live=(gap<=40.00001)&(height>=19.99999)
        def f(x):return round(float(x),4)
        for k,a in enumerate(r['attempts']):
            b,e=a['start']*5,a['end']*5
            x=np.array([t['sent'] for t in log[i][b//5:e//5]]).reshape(-1,14)
            observed=np.flatnonzero(live[b:e])
            aligned=bool(len(observed))
            contact_lost=aligned and gap[e-1]>40.00001
            max_jaw=float(x[observed[0]:,13].max()) if aligned else None
            reopen=bool(aligned and max_jaw>2.45)
            clean=not k and case=='clean'
            u=a['start']+j['A']+4
            tcp_err=np.linalg.norm(h[u*5-1,:2]-p[u*5-1,:2])*1000
            movement=np.linalg.norm(h[e-25:e]-h[e-26],axis=1)*1000
            ok=not k and len(r['attempts'])==1 and a['ok']
            if ok:
                tail=np.array([t['sent'] for t in log[i][a['end']:]]).reshape(-1,14)
                np.testing.assert_allclose(tail,np.tile(x[-1],(len(tail),1)),atol=1e-5,rtol=0)
                assert len(tail)>=100
            yield dict(seed=r['seed'],method=j['label'],color=col,case=case,A=j['A'],attempt=k+1,
                judgement=a['truth'],pred=a['pred'],strict=a['ok'],first_clean=clean,
                horizontal_shift=case in ('early','late') and k==0,
                forced_jaw=(case=='release' and k==0),
                max_jaw_after_evidence=max_jaw,reopen=reopen,lost_proximity=bool(contact_lost),
                unforced_loss=bool(contact_lost and not reopen and not (case=='release' and k==0)),
                early_closure=bool((m[b:u*5,i,13]<2.3).any()),align_xy_mm=f(tcp_err),
                check_hand_mm=f(movement.max()),last_gap_mm=f(gap[e-1]),last_height_mm=f(height[e-1]),
                extended=ok,continuous100=bool(live[e:e+100].all()) if ok else None,
                far100=bool(gap[e:e+100].max()>40.00001) if ok else None)
def main():
    cv2.setNumThreads(1)
    orig,new=read(BASE),read(V.WEIGHTS)
    jobs=[j for j in read('logs/v053_plan.json')['jobs'] if j['split']=='test']
    score=read(OUT/'scores.json')
    assert digest(V.WEIGHTS)==score['verifier_sha256']
    checks=read('logs/v053_deploy.json')
    for label,key in score['weights'].items():
        assert checks['models'][label]['sha']==key==digest('weights/v053/'+label+'_601.pt')
    items=[]
    for j in jobs:
        for r,x in observed(j):
            t=V.CLASSES.index(r['truth'])
            items.append(dict(**r,old=V.CLASSES[V._prob(orig,x).argmax()],new=V.CLASSES[V._prob(new,x).argmax()]))
    assert len(items)==len(score['attempts'])
    output={}
    for a in (1,2):
        rs=[r for r in items if r['attempt']==a]
        def values(k):return np.array([V.CLASSES.index(r[k]) for r in rs],int)
        output['attempt'+str(a)]={k:V.metrics(values('truth'),values(k)) for k in ('old','new')}
    rows=[r for j in jobs for r in longcheck(j)]
    for g in ('Mean','BC','Head','Full'):
        a=[r for r in rows if r['method']==g]
        obs=[r for r in a if r['extended']]
        first=[r for r in a if r['attempt']==1]
        output[g]=dict(n=len(a),unforced=sum(r['unforced_loss'] for r in a),
             unforced_clean=sum(r['unforced_loss'] and r['first_clean'] for r in a),
             extended=len(obs),pass100=sum(r['continuous100'] for r in obs),separation100=sum(r['far100'] for r in obs),
             premature=sum(r['early_closure'] for r in first),hand50=sum(r['check_hand_mm']>50 for r in first))
    save_rows(OUT/'extended.csv',rows)
    save_rows(OUT/'verifier_replay.csv',items)
    (OUT/'extra.json').write_text(json.dumps(output,indent=1,allow_nan=False))
    for g in ('Mean','BC','Head','Full'):print(g,output[g])
if __name__=='__main__':main()
