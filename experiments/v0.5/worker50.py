"""Frozen 5-step action features. State belongs to the caller, never to this shared worker."""
import contextlib,json,sys
import numpy as np
from actor43 import _model_input,_world_dims
from worker45 import actor, decode


def actions(live,images,ctx,commands=False):
    import av,torch
    from observe import motion, prepare_frame
    from features import encode
    from train import amp
    a=ctx['arm']
    home=np.array(ctx['home'])
    obs=np.array(ctx['state'])
    state=np.stack([_model_input(o,home) for o in (obs,ctx['prev'])])
    with torch.inference_mode():
        frames=[av.VideoFrame.from_ndarray(np.ascontiguousarray(x),format='rgb24') for x in images]
        v=encode(live.dino,np.stack([prepare_frame(f) for f in frames]))[None]
        s=torch.as_tensor(state,device=live.sm.device,dtype=torch.float32)
        anchors=(s-live.am)/live.std
        now=anchors[:1]
        past=motion(anchors[1:],now)
        history=torch.cat((motion(now,now),past,past))
        x=torch.as_tensor(ctx['signal'],device=s.device,dtype=s.dtype)
        with amp():
            z=live.model.encoder(v,(s[:1]-live.sm)/live.ss)
            mu,_=live.goal(z.expand(3,-1),history,now.expand(3,-1),x,live.model.control)
        blocks=(mu.float()*live.std+live.am).cpu().numpy()
    values=[]
    arm_now=obs.reshape(2,7)[a,[0,1,2,6]]
    for block in blocks:
        p=_world_dims(block,home)[:,[3*a,3*a+1,3*a+2,a+6]]
        shift=p[-1]-arm_now
        trend=p[-2:].mean(0)-p[:2].mean(0)
        values.append([shift[2],trend[2],np.linalg.norm(trend[:2]),trend[3],np.linalg.norm(shift[:2])])
    if not np.isfinite(values).all():raise ValueError('invalid actor features')
    if commands:return dict(actions=np.array(values).tolist(),blocks=[_world_dims(x,home).tolist() for x in blocks])
    return np.array(values)


def serve():
    import cv2
    cv2.setNumThreads(1)
    live=actor()
    yield dict(ready=True)
    for line in sys.stdin:
        r=json.loads(line)
        yield actions(live,decode(r['rgb']),r['ctx'],commands=True)

if __name__=='__main__':
    stream=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for item in serve():
            print(json.dumps(item,allow_nan=False),file=stream,flush=True)
