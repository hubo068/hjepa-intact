"""Decode all selected legacy tracks in timestamp order. No task-index reads."""
from replay57 import TASKS,ROOT,SPLIT,OUT,files,load,save,split,data
import numpy as np
import av,cv2,csv,hashlib,time
from collections import defaultdict
from pathlib import Path
cv2.setNumThreads(1)
CACHE=OUT/'signals'
NAMES=('green','pink','blue','apple','pear','banana','basket')
RANGES=[((25,50,90),(45,240,251)),((137,13,74),(179,108,245)),((94,83,65),(129,255,245)),
        ((0,104,55),(8,255,225)),((21,35,96),(36,172,250)),((18,117,70),(35,255,230)),
        ((5,42,65),(18,180,235))]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def columns(rows,path):
    with path.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def features(rgb,front,buttons):
    """Return only current-frame statistics from a 320x240 image."""
    im=cv2.cvtColor(rgb,cv2.COLOR_BGR2HSV)
    masks=[cv2.inRange(im,*RANGES[k]) for k in (range(3) if buttons else range(3,7))]
    if not buttons:
        masks[0]|=cv2.inRange(im,(165,93,49),(179,255,235))
    out=[]
    for mask in masks:
        raw=mask[55:228] if front else mask[64:224]
        m=cv2.moments(raw,binaryImage=True)
        area=m['m00'];cx=m['m10']/max(1.,area);cy=m['m01']/max(1.,area)+(55 if front else 64)
        if front:
            crops=(mask[46:120,55:265],mask[122:221],mask[55:229,:100],mask[55:229,100:220],mask[55:229,220:320])
        else:
            crops=(mask[138:182,132:188],mask[110:187,101:219],mask[88:174,72:248],mask[140:217,100:220],mask[100:177,120:200])
        out.append([area,cx,cy,*[cv2.countNonZero(p) for p in crops]])
    return out

def extract(p,front,buttons):
    rows=[]
    with av.open(str(p)) as v:
        info=v.streams.video[0]
        info.thread_count=1
        assert info.width==640 and info.height==480
        assert float(info.average_rate)==20
        for i,f in enumerate(v.decode(video=0)):
            if abs(float(f.pts*f.time_base)-i/20.)>1.e-4:raise ValueError((p,i,f.pts,f.time_base))
            bgr=f.to_ndarray(format='bgr24')
            rows.append(features(cv2.resize(bgr,(320,240),interpolation=cv2.INTER_AREA),front,buttons))
    return np.asarray(rows,np.float32)

def overview():
    fixed=split()
    CACHE.mkdir(exist_ok=True)
    rows=[]
    global_data={}
    for task in TASKS:
        meta=load(ROOT/task/'meta/info.json')
        assert meta['fps']==20 and meta['features']['action']['names']==meta['features']['observation.state']['names']
        global_data[task]=dict(fields=meta['features']['action']['names'],n=meta['total_episodes'],total_frames=meta['total_frames'])
        checked=defaultdict(list)
        for part in ('dev','val'):
            for i in fixed[task][part]:
                s,a,t=data(task,i)
                assert np.max(np.abs(t-np.arange(len(t))/20))<1.e-5
                fs=files(task,i)
                r=dict(task=task,part=part,episode=i,n=len(t),duration=float(t[-1]),
                    delta0=float(np.abs(s-a).mean()),delta1_max=float(np.abs(s[1:]-a[:-1]).max()),
                    jaw_twin=float(np.abs(s[:,[6,13]]-s[:,[20,27]]).max()),
                    init_max=float(np.abs(s[0,[0,1,2,3,4,5,7,8,9,10,11,12]]).max()),
                    anchor_diff=float(np.abs(a[-1]-s[-1]).max()),
                    timestamp_error=float(np.abs(t-np.arange(len(t))/20).max()),
                    payload=hashlib.sha256(s.tobytes()+a.tobytes()).hexdigest())
                for k,p in zip(('parquet','face','left','right'),fs):r[k]=digest(p)
                checked[r['payload']].append(i)
                rows.append(r)
        dupl=[v for v in checked.values() if len(v)>1]
        global_data[task]['duplicate_state_action']=dupl
        global_data[task]['duplicate_views']={k:len([r for r in rows if r['task']==task])-len({r[k] for r in rows if r['task']==task}) for k in ('face','left','right')}
        print(task,'payload duplicates',dupl,'maxdelta',max(r['delta1_max'] for r in rows if r['task']==task),flush=True)
    return rows,global_data

def main():
    rows,gd=overview()
    if not (OUT/'integrity.csv').exists():columns(rows,OUT/'integrity.csv')
    if not (OUT/'schema.json').exists():save(OUT/'schema.json',gd)
    for n,r in enumerate(rows[::-1]):
        task,i=r['task'],r['episode']
        path=CACHE/(task+'_'+str(i)+'.npz')
        if path.exists():continue
        x=[extract(p,k==0,task==TASKS[1]) for k,p in enumerate(files(task,i)[1:])]
        counts=[len(z) for z in x]
        print(time.ctime(),n+1,task,i,r['n'],counts,flush=True)
        assert counts==[r['n']]*3,(task,i,counts)
        np.savez(path,maps=np.stack(x,1))
    if not (OUT/'video.json').exists():
        save(OUT/'video.json',dict(episodes=len(rows),streams=3*len(rows),frames=sum(r['n'] for r in rows)*3,fps=20,shape=[480,640,3]))
if __name__=='__main__':main()
