"""Private child of run43, using the project's training environment."""
import base64
import contextlib
import json
import sys
import numpy as np
import cv2

def process():
    from actor43 import Transformer
    net=Transformer('intact')
    yield dict(ready=True)
    for line in sys.stdin:
        req=json.loads(line)
        if req.get('reset'):
            net.reset()
            yield dict(ready=True)
            continue
        images=[cv2.imdecode(np.frombuffer(base64.b64decode(x),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy() for x in req['rgb']]
        cmd,stats=net.step(images,np.array(req['state']),np.array(req['reference']))
        yield dict(cmd=cmd.tolist(),stats=stats)

if __name__=='__main__':
    reply=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for row in process():
            print(json.dumps(row,allow_nan=False),file=reply,flush=True)
