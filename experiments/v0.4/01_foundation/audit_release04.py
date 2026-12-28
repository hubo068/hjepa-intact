"""Quantify the post-success diagnostic replay, independently of the official score."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from audit_grasp04 import PAPERS,aligned

def audit(folder):
    d=json.loads((folder/'extended.json').read_text())
    rows=d['rows']
    source=folder.parent/d['source']
    official=json.loads((source/'official.json').read_text())
    n=official['actual_steps']
    assert len(rows)==595 and official['reason']=='success' and n<len(rows)
    assert not any(r['matched'] for r in rows[:n-1])
    matched=[r['matched'] for r in rows[n-1:]]
    ee=np.array([r['ee'] for r in rows])
    home=np.array([r['home_mm'] for r in rows])
    tail=rows[-10:]
    forces=np.array([r['contact'] for r in tail])
    init=np.array(json.loads((source/'feedback.jsonl').read_text().splitlines()[0])['observation']).reshape(2,7)
    angles=(Rotation.from_euler('xyz',init[:,3:6]).inv()*Rotation.from_euler('xyz',ee[-1,:,3:6])).magnitude()
    pos={k:np.array([r['object'][k][:3] for r in rows]) for k in PAPERS}
    targets={k:np.array([r['object'][p][:3] for r in rows]) for k,p in PAPERS.items()}
    spans={k:float(np.linalg.norm(np.ptp(x[-10:],axis=0))*1000) for k,x in pos.items()}
    valid=all(aligned(r,k) for r in tail for k in PAPERS)
    result=dict(source=d['source'],steps=len(rows),first_match=n,
                consecutive_matches_since_cutoff=sum(matched),all_matched=all(matched),
                official_cutoff_replay_grips=ee[n-1,:,6].tolist(),last_grips=ee[-1,:,6].tolist(),
                final_home_mm=home[-1].tolist(),final_angle_error_degrees=np.rad2deg(angles).tolist(),
                max_tail_contact_N=float(forces.max()),final_10_steps_aligned=valid,
                final_10_steps_span_mm=spans,
                max_height_mm={k:round(float((x[20:,2].max()-x[19,2])*1000),3) for k,x in pos.items()},
                final_delta_mm={k:((p[-1]-targets[k][-1])*1000).tolist() for k,p in pos.items()})
    result['passed']=bool(valid and all(matched) and max(spans.values())<2 and forces.max()<1
                          and ee[-10:,:,6].min()>4 and home[-1].max()<5 and np.rad2deg(angles).max()<1)
    (folder/'release_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result

if __name__=='__main__': print(audit(Path(sys.argv[1])))
