"""Post-hoc, read-only mechanism diagnostics. No training labels or online decisions."""
from pathlib import Path
import json,csv,numpy as np
from score51 import _tcp
from audit53 import csv_table,load
from scipy.spatial.transform import Rotation
def build(row):
    d=Path('runs')/row['run']
    slot=int(row['i'])
    pose=np.load(d/'measured.npy',mmap_mode='r')[:,slot,7:]
    pts=np.load(d/'centers.npy',mmap_mode='r')[:,slot,int(row['color'])]
    seq=[z for z in map(json.loads,(d/'trace.jsonl').open()) if z['i']==slot]
    act=np.array([z['sent'] for z in seq]).reshape(-1,14)[:,7:]
    hand=_tcp(pose)
    h=(pts[:,2]-pts[19,2])*1000
    gap=np.linalg.norm(hand-pts,axis=1)*1000
    live=(gap<=40.00001)&(h>=19.99999)
    assert (row['continuous']=='True')==bool(live[-25:].all() and row['success']=='True')
    # Maximum excursion from step 115. Rotation magnitude is independent of Euler wrap.
    def excursion(a):
        delta=Rotation.from_euler('xyz',a[115:,3:6])*Rotation.from_euler('xyz',pose[114,3:6]).inv()
        return float(np.max(np.rad2deg(delta.magnitude())))
    def maxdist(a):return float(np.linalg.norm(_tcp(a[115:])-hand[114],axis=1).max()*1000)
    def f(v):return round(float(v),4)
    pre=bool(live[114])
    tail=bool(live[115:].all())
    z={k:row[k] for k in ['seed','color','label','run','i','success','continuous','pinned']}
    z.update(evidence115=pre,tail_evidence=tail,height115_mm=f(h[114]),height135_mm=f(h[134]),height140_mm=f(h[139]),
             gap115_mm=f(gap[114]),gap140_mm=f(gap[139]),jaw115=f(pose[114,6]),jaw_range=f(np.ptp(pose[115:,6])),
             max_hand_mm=f(maxdist(pose)),max_cmd_mm=f(maxdist(act)),max_hand_deg=f(excursion(pose)),max_cmd_deg=f(excursion(act)))
    return z,hand[:115]
def main():
    out=Path('runs/v052p_diagnostics')
    out.mkdir(exist_ok=True)
    for panel in ['regression','challenge']:
        with Path('runs/v052far_report',panel+'.csv').open() as stream:
            table=[build(r) for r in csv.DictReader(stream) if r['label'] in ('Full','Hold')]
        assert len(table)==80
        ref={(r['seed'],r['color']):h for r,h in table if r['label']=='Full'}
        rows=[]
        for r,h in table:
            r['prior_max_difference_mm']=round(float(np.max(np.linalg.norm(h-ref[r['seed'],r['color']],axis=1))*1000),4)
            rows.append(r)
        csv_table(out/(panel+'_tail.csv'),rows)
        for method in ('Full','Hold'):
            group=[r for r in rows if r['label']==method]
            print(panel,method,'115 present, retained all 25 from these, max drift and median pre discrepancy',
                  sum(r['evidence115'] for r in group),sum(r['evidence115'] and r['tail_evidence'] for r in group),
                  max(r['max_hand_mm'] for r in group),np.median([r['prior_max_difference_mm'] for r in group]))
if __name__=='__main__':main()
