"""Inference on a learned recovery head, isolated from simulator APIs."""
import cv2,json,base64
from run43 import Child
import numpy as np

class Sensors:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:self.head=dict(f)

    def decide(self,ctrl,phase,gap,vis):
        from worker45 import physical,predict
        x=physical(ctrl.images,ctrl.state,ctrl.arm,gap,phase,vis)
        return predict(self.head,x)

class Advisor(Child):
    program='worker45.py'

    def decide(self,ctrl,phase,gap,vis):
        images=ctrl.frame_bytes or [base64.b64encode(cv2.imencode('.jpg',im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])[1]).decode() for im in ctrl.images]
        req=dict(rgb=images,home=ctrl.start.ravel().tolist(),state=ctrl.state.ravel().tolist(),arm=int(ctrl.arm),
                 color=int(ctrl.color),gap=float(gap),wrist=vis.tolist(),phase=phase)
        print(json.dumps(req,allow_nan=False),file=self.proc.stdin,flush=True)
        return self.receive()
