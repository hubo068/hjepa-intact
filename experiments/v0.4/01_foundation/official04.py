"""One unmodified ManipArena-Sim episode. Save I/O, check repeated feedback and final score."""
import json
import os
import re
import subprocess
from pathlib import Path
import numpy as np
import cv2
import imageio_ffmpeg
from audit import ROOT,save
from bridge04 import eval_config,start
from serve04 import Live04,FIT,IsaacConvention
from trajectory04 import Project,DIMS
from audit_official04 import episode_end

BASE=ROOT/"runtime/isaac04"
SIM=BASE/"sim"
OUT=ROOT/"runs"/os.environ["RUN"]
XYZ=[0,1,2,7,8,9]
JAW=[6,13]


class EvalPolicy:
    def __init__(self):
        self.live=IsaacConvention(Live04(FIT))
        self.trace=[]
        self.connections=0
        self.frames=[]

    def reset(self):
        self.connections+=1
        self.live.reset()
        self.project=None

    def step(self,images,state):
        proposed=self.live.step(images,state)
        # H-jaw command units -> [0,3]. All poses are initial-relative here.
        block=proposed.copy()
        block[:,JAW]=np.clip(block[:,JAW]*3/5.717175,0,3)
        if self.project is None:
            initial=state.copy()
            initial[JAW]=np.clip(initial[JAW]*3/5.717175,0,3)
            self.project=Project(np.array([-.25,-.25,-.20,0.]*2),
                                 np.array([.25,.25,.20,3.]*2),initial[DIMS])
        # Cap excursions while checking the as-yet uncalibrated reference frame.
        block[:,XYZ]=np.clip(block[:,XYZ],state[XYZ]-.020,state[XYZ]+.020)
        sent,info=self.project(block)
        sent[:,JAW]*=5.717175/3
        i=len(self.trace)
        panel=np.hstack([cv2.resize(images[0],(640,360)),
                         np.vstack([cv2.resize(x,(240,180)) for x in images[1:]])])
        strip=np.full((42,880,3),[18,26,39],np.uint8)
        cv2.putText(strip,f"Isaac Sim   /   sort_blocks   /   INTACT + QP      |      observation {i:03}    {i*5/30:.2f} s",
                    (14,28),0,.65,(222,244,249),1,cv2.LINE_AA)
        self.frames.append(np.vstack([strip,panel]).tobytes())
        for j,img in enumerate(images):
            if i<4 or i%10==0:
                cv2.imwrite(str(OUT/f"frame_{i:03}_{j}.jpg"),img[:,:,::-1])
        row=dict(index=i,observation=state.tolist(),predicted=proposed.tolist(),sent=sent.tolist(),
                 rgb_std=[float(im.std()) for im in images],shapes=[list(im.shape) for im in images],**info)
        self.trace.append(row)
        with (OUT/"feedback.jsonl").open("a") as f:
            print(json.dumps(row,allow_nan=False),file=f)
        print("query",i,"image std",row["rgb_std"],"input",state.tolist(),flush=True)
        return sent


def main(policy=None):
    OUT.mkdir()
    steps=int(os.environ.get("STEPS","800"))
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    env={k:v for k,v in os.environ.items() if k not in
        ("PYTHONPATH","CUDA_VISIBLE_DEVICES","MUJOCO_GL","MUJOCO_EGL_DEVICE_ID","PYOPENGL_PLATFORM")}
    # Renderer GPU numbers are absolute. Avoid filtering CUDA ordinals independently of Vulkan.
    icd="/etc/vulkan/icd.d/nvidia_icd.json"
    env.update(HOME=str(BASE/"home"),OMNI_KIT_ACCEPT_EULA="YES",ACCEPT_EULA="Y",OMNI_KIT_ALLOW_ROOT="1",
               LD_LIBRARY_PATH=f"{BASE}/compat:{BASE}/py/lib",VK_ICD_FILENAMES=icd,VK_DRIVER_FILES=icd,
               PATH=f"{BASE}/labenv/bin:/usr/local/bin:/usr/bin:/bin",PYTHONNOUSERSITE="1",
               XDG_CACHE_HOME=str(BASE/"home/.cache"))
    py=str(BASE/"labenv/bin/python")
    absolute=policy is not None
    if policy is None:
        policy=EvalPolicy()
    log=OUT/"evaluation.log"
    with start(lambda:policy) as port:
        cfg=eval_config(port,max_steps=steps)
        cfg["policy_config"]["ee_pose_normalize"]=not absolute
        cfg.update(format="bimanual_lerobot",working_path=str(OUT/"export"))
        save(OUT/"robot04.json",cfg)
        cmd=[py,"-u","scripts/eval.py","--robot","bimanual","--task","sort_blocks",
             "--config",str(OUT/"robot04.json"),"--device","cuda:"+gpu,"--viz","none",
             "--kit_args=--allow-root --/renderer/multiGpu/enabled=false --/renderer/activeGpu="+gpu]
        mode=policy.mode if absolute else "direct INTACT with bounded QP"
        save(OUT/"invocation.json",dict(cmd=cmd,steps=steps,cwd=str(SIM),mode=mode))
        print(cmd,flush=True)
        with log.open("w") as f:
            try:
                res=subprocess.run(cmd,cwd=SIM,env=env,timeout=900,
                                   stdout=f,stderr=subprocess.STDOUT)
            except subprocess.TimeoutExpired:
                res=subprocess.CompletedProcess(cmd,124)
    txt=log.read_text(errors="replace")
    score=re.findall(r"Success rate:\s+[\d.]+%\s+\((\d+)/(\d+)\)",txt)
    n=len(policy.trace)
    errors=[x for x in txt.splitlines() if "[RobotPolicy]" in x and ("error" in x.lower() or "failed" in x.lower())]
    motion=max([0.]+[float(np.max(np.abs(np.array(r["observation"])[XYZ]-np.array(policy.trace[0]["observation"])[XYZ])))
                      for r in policy.trace])
    images_ok=n>=2 and all(min(r["rgb_std"])>1. for r in policy.trace[1:])
    try:
        actual,reason=episode_end(txt,steps,n)
    except ValueError as exc:
        actual,reason=None,str(exc)
    ok=bool(res.returncode==0 and not errors and score and score[-1][1]=="1" and
            policy.connections==1 and images_ok and motion>1e-5 and actual is not None)
    result=dict(exit_code=res.returncode,score=score,queries=n,connections=policy.connections,
                inference_errors=errors,xyz_motion_m=motion,images_ok=images_ok,closed_loop_verified=ok,
                actual_steps=actual,reason=reason,step_limit=steps)
    save(OUT/"official.json",result)
    print(result)
    if policy.frames:
        writer=imageio_ffmpeg.write_frames(str(OUT/"observations.mp4"),(880,402),fps=6,
                codec="libx264",pix_fmt_in="rgb24",quality=8,macro_block_size=2,
                output_params=["-threads","2","-movflags","+faststart"])
        writer.send(None)
        try:
            for frame in policy.frames: writer.send(frame)
        finally:
            writer.close()
    if not ok:
        print(txt[-1600:])
        raise SystemExit(1)


if __name__=="__main__": main()
