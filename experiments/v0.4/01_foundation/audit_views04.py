"""Offline only. Compare front RGB estimates to independent simulator pose logs."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from scene04 import detect as old
from sort04 import locate, detect, backproject, COLORS

def truth(d):
    return np.array([[d[c+'_brick'][:2],d[('pink' if c=='red' else c)+'_paper'][:2]] for c in COLORS])

def audit(root):
    rows=[]
    for path in sorted(root.glob('seed_*.json')):
        series=json.loads(path.read_text())
        frames=[cv2.imread(str(root/f'{path.stem}_{t}.jpg'))[:,:,::-1] for t in (10,15,20)]
        gt=truth(series['20'])
        hist=[detect(x) for x in frames]
        score=[float(x[2,1,2]) for x in hist]
        dist=[float(np.linalg.norm(backproject(x[2,1,:2],-.233)-truth(series[str(t)])[2,1])*1000)
              if x[2,1,2]>=.45 else None for x,t in zip(hist,(10,15,20))]
        est=locate(hist)
        row=dict(seed=int(path.stem.split('_')[-1]),green_score=score,
                 old_count=sum(int(old(frame)[2,1,2]>=.45) for frame in frames),
                 green_error_mm=dist,accepted=est is not None,truth=gt.tolist(),
                 errors_mm=None if est is None else (1000*np.linalg.norm(est-gt,axis=-1)).tolist(),
                 estimates=None if est is None else est.tolist())
        rows.append(row)
        print(row['seed'],'accepted',row['accepted'],'errors mm',np.round(row['errors_mm'],1).tolist() if row['accepted'] else '-')
    valid=[x for x in rows if x['accepted']]
    green=[v for x in rows for v in x['green_error_mm'] if v is not None]
    def stats(y):
        return dict(n=len(y),median_mm=float(np.median(y)),max_mm=float(np.max(y))) if len(y) else dict(n=0)
    summary=dict(layouts=len(rows),distinct_layouts=len({tuple(np.rint(1000*np.array(x['truth'])[:,0].ravel())) for x in rows}),
                 complete=len(valid),frames=len(rows)*3,green_old=sum(x['old_count'] for x in rows),
                 green=stats(green),green_within_15mm=sum(d<=15 for d in green),
                 accepted_blocks=stats([e[0] for x in valid for e in x['errors_mm']]),
                 accepted_papers=stats([e[1] for x in valid for e in x['errors_mm']]))
    print(summary)
    (root/'view_check.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False)+'\n')
    return summary

if __name__=='__main__': audit(Path(sys.argv[1]))
