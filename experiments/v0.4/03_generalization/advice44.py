"""Run the frozen actor under the project's PyTorch environment from Isaac."""
import base64,json,cv2
from run43 import Child

class Advisor(Child):
    program='worker44.py'

    def suggest(self,images,state,home,arm,kind,start,target):
        rgb=[base64.b64encode(cv2.imencode('.jpg',im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])[1]).decode() for im in images]
        req=dict(rgb=rgb,state=state.flatten().tolist(),home=home.flatten().tolist(),arm=arm,
                 kind=kind,start=start.tolist(),target=target.tolist())
        print(json.dumps(req,allow_nan=False),file=self.proc.stdin,flush=True)
        return self.receive()
