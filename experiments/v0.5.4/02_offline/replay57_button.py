"""Causal event reconstruction. No task keys, order labels or future images in the detector."""
from collections import Counter,defaultdict
import numpy as np

COLORS=('green','pink','blue')
METHODS=('front','wrist','one','swapped','fused')

class Observer:
    """One independent instance per episode. A sustained crossing emits one event."""
    def __init__(self,method='fused'):
        assert method in METHODS
        self.method=method
        self.count=np.zeros((2,3),int)
        self.records=[]
        self.start=None
        self.frame=-1

    def step(self,pose,maps):
        # maps[view, colour, feature]. Wrist feature 3 is area under the gripper.
        # The face reference is the initial image, with no reference to later peaks.
        self.frame+=1
        if self.start is None:self.start=maps[0,:,0].copy()
        signals=[]
        for arm in (0,1):
            s=pose[arm*7:arm*7+7]
            ready=s[0]>.055 and s[2]<.035 and s[4]>.75
            if self.method=='front':
                evidence=self.start-maps[0,:,0]
                threshold=200
            else:
                view=2-arm if self.method=='swapped' else 1+arm
                evidence=maps[view,:,3]
                threshold=700
            k=int(evidence.argmax())
            hit=(ready or self.method=='wrist') and evidence[k]>=threshold
            self.count[arm,np.arange(3)!=k]=0
            self.count[arm,k]=self.count[arm,k]+1 if hit else 0
            if self.count[arm,k]==(1 if self.method=='one' else 4):
                signals.append((float(evidence[k]),arm,k))
        if not signals:return None
        strength,arm,k=max(signals)
        raw=dict(frame=self.frame,arm=arm,color=COLORS[k],strength=strength)
        raw['new']=not self.records or self.records[-1]['color']!=COLORS[k]
        self.records.append(raw)
        return raw

def detect(pose,maps,method):
    obs=Observer(method)
    for p,m in zip(pose,maps):obs.step(p,m)
    return obs.records

def prefix_model(dev):
    """Observed colour chains only. No task labels in this dictionary."""
    counts=defaultdict(Counter)
    for row in dev:
        seq=row['sequence']
        for i,k in enumerate(seq):
            counts[tuple(seq[:i])][k]+=1
    return dict(counts)

def next_goal(counts,prefix):
    # Back off to the mode if the prefix has no development support.
    prefix=tuple(prefix)
    c=counts.get(prefix,counts.get((),{}))
    return max(COLORS,key=lambda k:c.get(k,0))

def predict(task,ids,part,cache,data):
    rows=[]
    for i in ids:
        pose,_,t=data(task,i)
        maps=np.load(cache/(task+'_'+str(i)+'.npz'))['maps']
        assert maps.shape==(len(t),3,3,8)
        for method in METHODS:
            events=detect(pose[:,:14],maps,method)
            seq=[r['color'] for r in events if r['new']]
            checks=0
            for k in (len(pose)//3,2*len(pose)//3):
                assert detect(pose[:k,:14],maps[:k],method)==[r for r in events if r['frame']<k]
                checks+=1
            rows.append(dict(episode=i,part=part,method=method,sequence=seq,
                events=events,prefix_checks=checks,n=len(t)))
    return rows

def forecast(rows):
    fitted=prefix_model([r for r in rows if r['method']=='fused' and r['part']=='dev'])
    for r in rows:
        if r['part']=='val' and r['method']=='fused':
            emitted=[]
            # At time zero, and immediately when an event first occurs.
            guesses=[dict(frame=0,color=next_goal(fitted,()))]
            for event in r['events']:
                if event['new']:
                    emitted.append(event['color'])
                    if len(emitted)<3:
                        guesses.append(dict(frame=event['frame'],color=next_goal(fitted,emitted)))
            r['next_guesses']=guesses
    return [dict(prefix=list(k),counts=dict(v)) for k,v in fitted.items()]

def main():
    from replay57 import TASKS,OUT,data,split,save
    from replay57_extract import CACHE
    task=TASKS[1]
    sp=split()[task]
    dev=predict(task,sp['dev'],'dev',CACHE,data)
    val=predict(task,sp['val'],'val',CACHE,data)
    rows=dev+val
    model=forecast(rows)
    save(OUT/'button_predictions.json',dict(rows=rows,prior=model))
    for method in METHODS:
        print(method,Counter(tuple(r['sequence']) for r in dev if r['method']==method))

if __name__=='__main__':main()
