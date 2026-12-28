"""Pair pre-loss observations and aligned successful commands on historical training layouts.
Retrospective corrective labels are matched demonstrations, never actual recoveries.
"""
from pathlib import Path
import json,csv,numpy as np
from score51 import _tcp
from verifier54 import _jobs,truth
from condition51 import Stream
from bridge51 import to_real
from features53 import acquire

def inputs(j,i):
    p=Path('runs')/j['name']
    m=np.load(p/'measured.npy')[:,i]
    pos=np.load(p/'centers.npy')[:,i]
    rows=[r for r in map(json.loads,(p/'trace.jsonl').open()) if r['i']==i]
    assert len(rows)==28
    return p,m,pos,rows
def samples(meta):
    norms=json.loads(Path('artifacts/v01/norm.json').read_text())
    lookup={(s,j['color'],j['label']):(j,i) for _,j,fold in _jobs() for i,s in enumerate(j['seeds']) if fold[s]!=0}
    audit=[]
    meta['paired_before_slip']=audit
    reserved=set(sum(json.loads(Path('logs/v053_plan.json').read_text())['split'].values(),[]))
    with Path('runs/v053_verifier/predictions.csv').open() as f:
        cases=[r for r in csv.DictReader(f) if r['truth']=='slip' and r['split']=='train'
               and r['method'] in ('BC','Head','Random','Full','One','Abs')]
    for row in cases:
        s,c=int(row['seed']),int(row['color'])
        assert s not in reserved
        j,i=lookup[s,c,row['method']]
        root,m,p,seq=inputs(j,i)
        assert truth(p[:135],m[:135],c)=='slip'
        cmd=np.asarray([v['sent'] for v in seq]).reshape(-1,14)
        rec=dict(seed=s,color=c,method=j['label'],run=j['name'],i=i,packets=[],windows=0)
        audit.append(rec)
        if cmd[95:135,13].max()>2.45:
            rec['excluded']='commanded_opening'
            continue
        for label in ['Geo','Full','Head','Random','BC']:
            if (s,c,label) not in lookup or j['label']==label:continue
            jr,ir=lookup[s,c,label]
            _,mr,pr,ref=inputs(jr,ir)
            if np.max(np.linalg.norm(pr[19]-p[19],axis=1))>1e-5:continue
            fine=(pr[-25:,c,2]-pr[19,c,2]>=.02)&(np.linalg.norm(pr[-25:,c]-_tcp(mr[-25:,7:]),axis=1)<=.04)
            if fine.all():break
        else:
            rec['excluded']='no_successful_match'
            continue
        rec.update(reference=jr['name'],reference_slot=ir)
        st=Stream(norms)
        packet=[]
        for k,v in enumerate(seq[:25]):
            # Proprioception and action history do not depend on the visual signal.
            state=np.asarray(v['obs'])
            proprio=st.step(to_real(state,np.asarray(seq[0]['obs'])),np.zeros(40),k/6.,arm=1,color=c,skill='lift')
            if k not in [18,21,24] or 'x' not in v or 'target' not in v:continue
            t=k*5-1
            gap=np.linalg.norm(_tcp(m[t:t+1,7:])[0]-p[t,c])
            if gap>.022 or np.linalg.norm(_tcp(m[t:t+1,7:])-_tcp(mr[t:t+1,7:]))>.014:continue
            if k==24 and p[t,c,2]-p[19,c,2]<.02:continue
            y=np.asarray(ref[k]['sent'],np.float64)
            if k==24:
                # Transfer the demonstrated increment, not the endpoint of another execution.
                y[:,7:10]+=_tcp(m[t:t+1,7:])[0]-_tcp(mr[t:t+1,7:])[0]
            rec['packets'].append(k)
            for A in (7,10):
                d=dict(zstate=proprio['zstate'],anchor=proprio['anchor'],prev=proprio['prev'],x=v['x'],
                       state=state,color=c,q=k,u=k-12+A,A=A,retry=0,base=v['target'],target=v['target'],visible=1)
                from cache54 import example
                z=example(dict(input=d,q=k,color=c,obs=v['obs'],sent=y),s,0,k-12+A)
                packet.append(z)
        rec['windows']=len(packet)
        if packet:
            meta['split'][s]='train'
            yield root,i,packet,rec
if __name__=='__main__':
    meta={'split':{}}
    a=list(samples(meta))
    for x in meta['paired_before_slip']:print(x['seed'],x['method'],x.get('reference'),x['packets'],x.get('excluded'))
    print('UNIQUE_FAILURES',len(a),'WINDOWS',sum(len(x[2]) for x in a))
