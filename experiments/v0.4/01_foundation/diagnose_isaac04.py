"""Analyze only saved camera samples and feedback. Never feeds observations back to the policy."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from scene04 import detect,draw,COLORS


def summarize(folder):
    paths=sorted(folder.glob("frame_*_0.jpg"))
    det=[]
    ids=[]
    for p in paths:
        rgb=cv2.imread(str(p))[:,:,::-1]
        d=detect(rgb)
        det.append(d)
        ids.append(int(p.stem.split("_")[1]))
        cv2.imwrite(str(folder/("detect_"+p.name)),draw(rgb,d)[:,:,::-1])
    rows=[json.loads(s) for s in (folder/"feedback.jsonl").read_text().splitlines()]
    assert ids and max(ids)<len(rows)
    s=np.array([r["observation"] for r in rows]).reshape(-1,2,7)
    raw=np.array([r["predicted"] for r in rows]).reshape(-1,5,2,7)
    cmd=np.array([r["sent"] for r in rows]).reshape(-1,5,2,7)
    masks=np.array(det)[...,2]>=.45
    def values(v):
        return np.round(v,5).tolist()
    def counts(v):
        return v.reshape(len(v),-1).any(axis=1).sum().item()
    return dict(queries=len(rows),camera_samples=len(ids),query_ids=ids,threshold=.45,
        note="Recompressed sparse front views. Scores are not accuracy or contact labels.",
        detections={name:{"block":int(b),"paper":int(p)} for name,(b,p) in zip(COLORS,masks.sum(0))},
        complete_views=int(masks.all(axis=(1,2)).sum()),
        observed_min=values(s.min(0)),observed_max=values(s.max(0)),
        initial=values(s[0]),final_observation=values(s[-1]),
        terminal_clipped_by_20mm_gate=counts(abs(raw[:,-1,:,:3]-s[:,:,:3])>.020001),
        terminal_changed_by_projection_over_1mm=counts(abs(raw[:,-1,:,:3]-cmd[:,-1,:,:3])>.001),
        commanded_jaw_min=values(cmd[:,:,:,6].min((0,1))),commanded_jaw_max=values(cmd[:,:,:,6].max((0,1))),
        observed_jaw_below_1_after_first_10=(s[10:,:,6]<1).sum(0).tolist(),
        step_max_axis_mm=float(1000*abs(np.diff(cmd[:,:,:,:3].reshape(-1,2,3),axis=0)).max()),
        observed_translation_range_mm=values(1000*np.ptp(s[:,:,:3],axis=0)),
        last_ten_translation_range_mm=values(1000*np.ptp(s[-10:,:,:3],axis=0)))

if __name__=="__main__":
    root=Path(sys.argv[1])
    result=summarize(root)
    (root/"diagnostics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
