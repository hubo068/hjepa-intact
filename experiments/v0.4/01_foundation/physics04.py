"""Direct or official WebSocket transport for the local contact dynamics comparison."""
import os, json, base64, sys, importlib.util, time
from contextlib import nullcontext
import numpy as np
import cv2
import imageio_ffmpeg
from audit import ROOT,load,save
from table04 import Table,VisualServo,cfg
from scene04 import draw,detect
from bridge04 import start,CAMERAS,ARMS,eval_config

REV="8b1b53ddeec188da527e8004b0ecc9745b6469fb"
OFFICIAL=ROOT/"third_party"/("maniparena-sim-"+REV)
def client(port):
    path=OFFICIAL/"src/maniparena_sim/policy/server_client.py"
    spec=importlib.util.spec_from_file_location("official_policy_client",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c=mod.PolicyServerClient("127.0.0.1",port)
    assert c.connect()["action_horizon"]==5
    return c


def request(c,images,s):
    views={}
    for key,im in zip(CAMERAS,images):
        ok,jpg=cv2.imencode(".jpg",im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])
        assert ok
        views[key]=base64.b64encode(jpg).decode("ascii")
    resp=c.predict(dict(views=views,state=dict(zip(ARMS,np.split(s,2))),instruction="sort the blocks"))
    return np.concatenate([np.asarray(resp[k],np.float32) for k in ARMS],axis=1)


def video_frame(front,wrists,kind,seed,k,stage,m):
    canvas=np.full((384,704,3),[14,24,37],np.uint8)
    canvas[48:336,:512]=front
    for i,w in enumerate(wrists):
        canvas[48+144*i:192+144*i,512:]=cv2.resize(w,(192,144))
    for msg,y,color in [(f"MuJoCo   |   {kind}    /    seed {seed}    /    t = {k*.25:.2f}s",31,(126,224,218)),
                        (f"{stage}     |     matched {m['n']}/3     |     home {m['home']}",367,(245,245,245))]:
        cv2.putText(canvas,msg,(12,y),0,.64,color,1,cv2.LINE_AA)
    return canvas


def episode(folder,seed,kind,policy,port=None,steps=160,record=False):
    env=Table(seed)
    if policy: policy.reset()
    c=client(port) if port else None
    prefix=f"{kind}_{seed}"
    writer=None
    if record:
        writer=imageio_ffmpeg.write_frames(str(folder/(prefix+".mp4")),(704,384),fps=4,codec="libx264",
               pix_fmt_in="rgb24",quality=8,output_params=["-threads","2","-movflags","+faststart"])
        writer.send(None)
    snapshots=[]
    success_count=0
    trace=[]
    try:
        for k in range(steps):
            state=env.state()
            front=env.rgb("front")
            imgs=[front]+[env.rgb("wrist"+str(i)) for i in range(2)]
            if k==0:
                det=detect(front)
                cv2.imwrite(str(folder/(prefix+".jpg")),draw(front,det)[:,:,::-1])
            if kind=="hold":
                cmd=np.repeat(state[None],5,0)
            elif c is not None:
                cmd=request(c,imgs,state)
            else:
                cmd=policy.step(imgs,state)
            stage=getattr(policy,"stage",kind)
            stamp=video_frame(front,imgs[1:],kind,seed,k,stage,env.metrics())
            if writer: writer.send(stamp.tobytes())
            if k==0 or (hasattr(policy,"stage") and len(trace)>0 and trace[-1]["stage"]!=stage):
                snapshots.append(cv2.resize(stamp,(352,192)))
            env.execute(cmd)
            m=env.metrics()
            trace.append(dict(k=k,stage=stage,observation=state.tolist(),predicted=cmd.tolist(),
                              next_state=env.state().tolist(),**m))
            success_count=success_count+1 if m["pass_frame"] else 0
            if hasattr(policy,"stage") and stage in ("done","stop"): break
        if snapshots and record:
            if len(snapshots)%2: snapshots.append(np.zeros_like(snapshots[-1]))
            cv2.imwrite(str(folder/(prefix+"_stages.jpg")),np.vstack([np.hstack(snapshots[i:i+2])
                    for i in range(0,len(snapshots),2)])[:,:,::-1])
        with (folder/(prefix+".jsonl")).open("w") as f:
            for row in trace: print(json.dumps(row,allow_nan=False),file=f)
        return dict(kind=kind,seed=seed,transport="official_client" if port else "direct",blocks=len(trace),
                success=success_count>=3,stage=stage,reason=getattr(policy,"fail",None),
                transitions=getattr(policy,"transitions",[]),first_detections=det.tolist(),**m)
    finally:
        if writer: writer.close()
        if c: c.close()
        env.close()


def main():
    folder=ROOT/"runs"/os.environ["RUN"]
    folder.mkdir()
    for seed in [90,91]:
        for kind in ("hold","servo"):
            r=episode(folder,seed,kind,VisualServo() if kind=="servo" else None,
                     steps=180 if kind=="servo" else 8,record=kind=="servo")
            save(folder/f"{kind}_{seed}.json",r)
            print(r)


if __name__=="__main__": main()
