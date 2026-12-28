"""Replay the trained heads at identical sensor observations. No task success is inferred."""
import cv2,numpy as np,json
from pathlib import Path
from worker45 import actor,features,predict
from learn45 import label

def run():
    cv2.setNumThreads(1)
    root=Path('runs')
    live=actor()
    with np.load(root/'v045_train/head.npz') as z:full=dict(z)
    with np.load(root/'v045_train/sensors.npz') as z:base=dict(z)
    samples=[]
    # first weak pressure grasp, followed by carrying feedback, pre-fix vs in-place closure
    for name,i in [('v045_stress',1),('v045_stress',3),('v045_splita_0',6)]:
        d=root/name
        stream=[x for x in map(json.loads,(d/'trace.jsonl').read_text().splitlines()) if x['i']==i]
        for j,x in enumerate(stream):
            if x['leg']!='red' or x['attempt']!=1 or not j:continue
            last=stream[j-1]
            if last['stage'] in ('check','verify'):phase='grasp'
            elif last['stage']=='carry':phase='carry'
            else:continue
            a=1
            gap=x['obs'][-1]-last['sent'][-1][-1]
            ims=[cv2.imread(str(d/f'{i}_{j:03}_{c}.jpg'))[:,:,::-1].copy() for c in range(3)]
            values=features(live,ims,x['obs'],stream[0]['obs'],a,gap,phase,x['wrist'][a])
            prob=predict(full,values)['prob']
            sensor=predict(base,values[:10])['prob']
            y,dist,h=label(x)
            samples.append(dict(run=name,slot=i,step=j*5,phase=phase,action=x['stage'],
                         label=y,height_mm=float(h[0]*1000),observations=sensor,intact=prob))
            print(name,i,j*5,x['stage'],y,round(h[0]*1000,2),round(sensor,3),round(prob,3))
    (root/'v045_report/same_input.json').write_text(json.dumps(samples,indent=2,allow_nan=False))
if __name__=='__main__':run()
