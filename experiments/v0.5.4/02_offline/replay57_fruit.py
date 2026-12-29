"""Kinematic pickup and causal visual cues in old fruit demonstrations."""
from replay57 import *
from replay57_extract import CACHE,columns,digest
import cv2,av
from collections import Counter
cv2.setNumThreads(1)
NAMES=('apple','pear','banana')
TASK=TASKS[0]

def detect(s):
    """Events are emitted only when the measured jaw starts to reopen."""
    events=[]
    for arm in (0,1):
        x=s[:,7*arm:7*arm+7].astype(float)
        active=None; peak=0.
        for j,v in enumerate(x):
            jaw=v[6]
            if active is None:
                peak=max(peak,jaw)
                if jaw<peak-.45:
                    if peak>1.8 and v[2]<.022 and v[0]>.04:
                        active=j;low=jaw
                    peak=jaw
            else:
                low=min(low,jaw)
                if jaw>low+.45:
                    start=active
                    history=x[start:j+1]
                    rise=float(1000*(history[:,2].max()-x[start,2]))
                    shift=float(1000*np.linalg.norm(v[:2]-x[start,:2]))
                    events.append(dict(arm=arm,close=start,release=j,lift_mm=rise,travel_mm=shift,
                        min_jaw=float(low),transport=bool(rise>=45 and shift>=60)))
                    peak=jaw;active=None
    return sorted(events,key=lambda r:r['release'])

def wrist(maps,row):
    # Apple, pear, banana HSV occupancy in a lower central wrist patch.
    begin,end=row['close'],row['release']
    values=maps[begin:end+1,row['arm']+1,:3,6]
    med=np.median(values,0)
    single=values[0]
    def identify(x):
        if max(x)<360:return 'unknown'
        return NAMES[int(np.argmax(x))]
    return dict(label=identify(med),single=identify(single),
                **{k+'_pixels':int(v) for k,v in zip(NAMES,med)})

def region(bgr):
    # Fixed image coordinates for this archived environment only.
    im=cv2.cvtColor(cv2.resize(bgr,(320,240),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(im[52:107,76:192])
    a=((h<4)|(h>166)) & (s>120)&(v>55)
    p=(h>=21)&(h<=36)&(s>34)&(s<110)&(v>105)
    b=(h>=18)&(h<=35)&(s>=128)&(v>=80)
    return np.array([a.sum(),p.sum(),b.sum()],int)

def probes(i):
    path=files(TASK,i)[1]
    s,_,_=data(TASK,i)
    values=[]
    with av.open(str(path)) as v:
        v.streams.video[0].thread_count=1
        for j,fr in enumerate(v.decode(video=0)):
            if j%5==0 or j==len(s)-1:
                values.append([j,*map(int,region(fr.to_ndarray(format='bgr24')))])
    return values

def baskets():
    sp=split()[TASK]
    for part in ('dev','val'):
        for i in sp[part]:
            path=CACHE/f'basket_{i}.npy'
            if path.exists():continue
            m=np.array(probes(i))
            np.save(path,m)
            print(i,m[0].tolist(),m[-1].tolist(),flush=True)

def progress(i):
    samples=np.load(CACHE/f'basket_{i}.npy')
    records=[]
    for k,r in enumerate(samples):
        q=samples[max(0,k-2):k+1,1:]
        current=np.median(q,axis=0)
        evidence=current>=[55,155,90]
        records.append(dict(frame=int(r[0]),count=int(evidence.sum()),
            **{name:bool(hit) for name,hit in zip(NAMES,evidence)},
            **{name+'_pixels':int(a) for name,a in zip(NAMES,current)}))
    return records

def analyze():
    sp=split()[TASK]
    summary=[];events=[];curve=[]
    for part in ('dev','val'):
        for i in sp[part]:
            s,_,t=data(TASK,i)
            maps=np.load(CACHE/(TASK+'_'+str(i)+'.npz'))['maps']
            assert maps.shape==(len(s),3,4,8)
            ev=detect(s)
            for j in (len(s)//3,len(s)*2//3):
                assert detect(s[:j])==[r for r in ev if r['release']<j]
            candidates=[r for r in ev if r['transport']]
            bas=dict(episode=i,part=part)
            labels=[];singles=[]
            for r in ev:
                w=wrist(maps,r)
                events.append(dict(**bas,**r,**w))
                if r['transport']:
                    labels.append(w['label']);singles.append(w['single'])
            batch=progress(i)
            curve.extend(dict(**bas,**r) for r in batch)
            last=batch[-1];initial=batch[0]
            summary.append(dict(**bas,candidates=len(ev),moves=len(candidates),
                identified=' '.join(labels),single=' '.join(singles),
                all_three=set(labels)==set(NAMES),single_all_three=set(singles)==set(NAMES),
                once_each=sorted(labels)==sorted(NAMES),start_count=initial['count'],end_count=last['count'],
                **{name:last[name] for name in NAMES}))
    stats={}
    for part in ('dev','val'):
        z=[r for r in summary if r['part']==part]
        stats[part]=dict(n=len(z),three_cycles=sum(r['moves']==3 for r in z),
            empty_at_start=sum(r['start_count']==0 for r in z),three_in_region=sum(r['end_count']==3 for r in z),
            **{k:sum(r[k] for r in z) for k in ['candidates','moves','all_three','once_each','single_all_three',*NAMES]})
    for name,rows in [('fruit_events',events),('fruit_progress',curve),('fruit_episodes',summary)]:
        columns(rows,OUT/(name+'.csv'))
    save(OUT/'fruit_scores.json',stats)
    print(stats)
if __name__=='__main__':
    import sys
    if '--baskets' in sys.argv:baskets()
    else:analyze()
