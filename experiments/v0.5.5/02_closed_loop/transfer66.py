"""Training-only integration check, spanning wrist retargeting and the TCP codec.

No retargeted instruction is sent to the simulator or a robot. Bounds are
diagnostics of cross-embodiment incompatibility, never dataset filters.
"""
import json
from pathlib import Path
import numpy as np
import cv2
import av

import calibrate65 as cal
import triplet62 as T
from baseline62 import save
from sensor65 import tcp,wrist


def images(out):
    # Frames visually inspected after the low/high check in calibrate65.py.
    name,s,_=next(cal._real())
    assert name=="real_000014"
    rows=[]
    for i,index in enumerate((408,224)):
        v=T.files(T.TASKS[0],14)[2+i]
        with av.open(str(v)) as stream:
            for j,frame in enumerate(stream.decode(video=0)):
                if j==index:
                    assert abs(frame.pts*frame.time_base-j/20)<1.e-5
                    dest=out/f"plateau{i}.jpg"
                    if not dest.exists():
                        assert cv2.imwrite(str(dest),frame.to_ndarray(format="bgr24"))
                    rows.append(dict(hand=i,frame=index,reading=float(s[index,cal.JAWS[i]]),
                                     sha=T.sha(dest)))
                    break
    assert len(rows)==2
    return rows


def run():
    home=T.read(Path("runs/v055c_train00_capture/config.json"))["home"][0]
    paths=Path("cache/v055c_calibration")
    nout=np.zeros(2,int)
    outside=np.zeros(2,int)
    worst=np.zeros(3)
    n=0
    for name,s,c in cal._real():
        with np.load(paths/(name+".npz")) as f:
            origin=f["history"][:,-1]
            y=cal.decode(origin,f["label"],"real").reshape(-1,14)
        new=cal.transfer(y,s[0],home,"real","sim")
        encoded=tcp(new)
        back=wrist(encoded)
        restored=cal.transfer(back,home,s[0],"sim","real")
        worst=np.maximum(worst,cal._max_error(y,restored))
        n+=len(y)
        grip=new[:,cal.JAWS]
        nout+=((grip<0)|(grip>5.717175)).sum(0)
        xyz=encoded.reshape(-1,2,7)[...,:3]
        outside+=((xyz<[-.37,-.71,-.230])|(xyz>[.34,.19,.36])).any(-1).sum(0)
    assert np.all(worst<[1.e-3,1.e-3,1.e-5])
    out=Path("runs/v055c_wrist_check")
    out.mkdir()
    result=dict(steps=n,nominal_home=home,limit_jaw=nout.tolist(),limit_tcp=outside.tolist(),
                roundtrip_mm_deg_jaw=worst.tolist(),plateau=images(out),
                note="no physical frame registration; no clipping or deployment")
    save(out/"transfer.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    run()
