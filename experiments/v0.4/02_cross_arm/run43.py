"""Unmodified official environment and termination conditions, selectable seed and controller."""
import base64,cv2,os,json,subprocess,time
from pathlib import Path
import numpy as np
from control43 import CrossController
from actor43 import Transformer

class Child:
    program='worker43.py'
    def __init__(self,device,out):
        py=Path('/root/anaconda3/envs/egm')
        src=Path(os.environ['PROJECT'])/'src'
        home=src.parent
        env=dict(os.environ,HOME='/root',LD_LIBRARY_PATH=str(py/'lib'),PATH=str(py/'bin')+':/usr/bin:/bin',
                 PYTHONPATH=f'{src}:{home}/runtime/traj04:{home}/runtime/v04',CUDA_VISIBLE_DEVICES=device,
                 PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl')
        self.proc=subprocess.Popen([str(py/'bin/python'),'-u',str(src/self.program)],cwd=home,env=env,
                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(out/'inference.log').open('w'),text=True)
        assert self.receive()['ready']
    def receive(self):
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError('INTACT worker exited. See inference.log')
        return json.loads(line)
    def step(self,views,state,ref):
        print(json.dumps(dict(rgb=views,state=state.tolist(),reference=ref.tolist()),allow_nan=False),file=self.proc.stdin,flush=True)
        reply=self.receive()
        return np.asarray(reply['cmd']),reply['stats']
    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=45)

def run(env,policy,out):
    method=os.environ.get('METHOD43','geometry')
    core=env.unwrapped
    mode=os.environ['CROSS43']
    seed=int(os.environ.get('SEED43',43))
    fixed=os.environ.get('TARGETS43')
    targets=json.loads((out.parent/fixed/'targets.json').read_text()) if fixed else {}
    ctrl=CrossController(mode,miss=mode in ('miss','fastmiss'),targets=targets)
    agent=Child(str(core.device).split(':')[-1],out) if method=='intact' else Transformer(method)
    obs,_=env.reset(seed=seed)
    steps=0
    print('RUN43',mode,seed,method,flush=True)
    with (out/'trace.jsonl').open('w') as f:
        for i in range(120):
            req=policy.build_model_input(obs)
            views=[req['views'][k] for k in ['camera_front','camera_left','camera_right']]
            jpg=[base64.b64decode(v) for v in views]
            images=[cv2.imdecode(np.frombuffer(v,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for v in jpg]
            state=np.concatenate([req['state'][k] for k in ['follow1_pos','follow2_pos']])
            stage,ref=ctrl.step(images,state)
            cmd,stats=agent.step(views if method=='intact' else images,state,ref)
            if not np.allclose(cmd[-1],ref[-1],rtol=0,atol=1e-7):raise RuntimeError('endpoint')
            for k,v in enumerate(jpg):(out/f'q{i:03}_{k}.jpg').write_bytes(v)
            # Open-loop physics measurements go to disk only after policy outputs are fixed.
            obj={k:b.data.root_pos_w[0].cpu().tolist()+b.data.root_lin_vel_w[0].cpu().tolist() for k,b in core.scene.rigid_objects.items()}
            row=dict(q=i,stage=stage,arm=ctrl.arm,color=ctrl.color,leg=ctrl.leg,attempt=ctrl.attempt,
                     obs=state.tolist(),det=ctrl.det[-1].tolist(),wrist=ctrl.wrist[-1].tolist(),events=ctrl.events,
                     ref=ref.tolist(),cmd=cmd.tolist(),stats=stats,objects=obj)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if ctrl.events or i%10==0:print('CTRL',i,stage,ctrl.events,flush=True)
            chunk=policy._response_to_action_chunk({'follow1_pos':cmd[:,:7],'follow2_pos':cmd[:,7:]},core,core.device)
            for a in chunk:
                obs,_,done,timed,_=env.step(a[None])
                steps+=1
                if done.any() or timed.any():break
            if done.any() or timed.any():break
    result=dict(method=method,mode=mode,seed=seed,targets=fixed,steps=steps,queries=i+1,success=bool(core.termination_manager.get_term('success')[0]),
                terminated=bool(done[0]),truncated=bool(timed[0]))
    (out/'result.json').write_text(json.dumps(result))
    print('DONE43',result,flush=True)
    if method=='intact':agent.close()
