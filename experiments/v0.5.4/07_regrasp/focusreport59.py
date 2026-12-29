"""Measure localized replays without pooling them with the random-layout results."""
from metric59 import *
from measure57 import _tcp
from study51 import digest,save

def audit(name):
    d=D/name
    cfg=read(d/'config.json');j=cfg['job']
    ref=D/j['reference']
    assert digest(ref/'state.npz')==j['sha']
    assert (L/(name+'.exit')).read_text().strip()=='0'
    t=j['origin'];index=cfg['objects'].index('green_brick')
    with np.load(ref/'state.npz') as data:
        old=data['objects'][:,:,index];prior=data['arm'][:,:,7:]
    rows=[]
    for method in j['branches']:
        tr=[json.loads(l) for l in (d/(method+'.jsonl')).read_text().splitlines()]
        with np.load(d/(method+'.npz')) as ar:x={k:ar[k] for k in ar.files}
        assert len(x['arm'])==590-t and not x['done'].any()
        for i in cfg['goals']:
            events=[r for r in tr if r['i']==i]
            s=j['seeds'][i]
            block=x['objects'][:,i,index]
            b=xyz(block,.02)
            Green=xyz(old[:,i],.02)
            z=(b[:,2]-Green[19,2])*1000.
            arm=x['arm'][:,i,7:];tip=_tcp(arm)
            gap=np.linalg.norm(tip-b,axis=1)*1000
            near=(gap<40)&(z>=20)
            trg=[e for e in events if e['retry']]
            q=trg[0]['q'] if trg else None
            start=5*q-t if q is not None else 460-t
            r_end=415-t
            m=trg[4]['retry'] if trg else None
            seen=bool(m and m['target'])
            pick=carry=False
            if seen:
                n,l,_=m['windows']
                pick,carry,_,_=attempt(near,start+20,n,l)
            paper=x['objects'][:,i,cfg['objects'].index('green_paper')]
            stable=(abs(block[:,:3]-paper[:,:3])<[.08,.12,.04]).all(1)&(np.linalg.norm(block[:,7:10],axis=1)<.5)
            drift=float(np.linalg.norm(block[-25:,None,:3]-block[None,-25:,:3],axis=-1).max()*1000)
            released=bool((arm[-25:,6]>4.).all() and (gap[-25:]>=40).all())
            placed=bool(stable[-25:].all() and drift<=5 and released)
            rows.append(dict(run=name,method=method,seed=s,origin=t,focus=s in (46914659,46447648),
                first5_block_error=float(1000*np.linalg.norm(b[:5]-Green[t:t+5],axis=1).max()),
                first5_hand_error=float(1000*np.linalg.norm(tip[:5]-_tcp(prior[t:t+5,i]),axis=1).max()),
                peak=float(z[:start].max()),initial15=bool(sustained(near[:min(start,r_end)],15)),
                first45=bool(not trg and near[400-t:445-t].all()),decision=q,
                why=m['why'] if m else None,found=seen,retry_pick=pick,retry_carry=carry,
                placed=placed,retry_success=bool(seen and pick and carry and placed),
                retry_point=m['target'] if m else None,drift=drift))
    return rows

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        rows=audit(name)
        for r in rows:
            if r['focus']:print(r)
        save(D/name/'focus_summary.json',rows)
