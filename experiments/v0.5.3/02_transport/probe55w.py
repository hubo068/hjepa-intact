"""Use a single official simulator instance per GPU for consecutive paired batches.
bench51.run resets, reseeds every slot, and rebuilds all trackers and workers each time.
"""
import argparse,sys,os,json,gc,contextlib,time,traceback
from pathlib import Path
import faulthandler
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
args.enable_cameras=True
app=AppLauncher(args).app

import torch
from maniparena_sim.environment.registry import bootstrap_arena_registry
bootstrap_arena_registry()
from maniparena_sim.environment.builder import build_eval_gym_env
from maniparena_sim.policy.robot_policy import RobotClosedloopPolicy,RobotPolicyConfig

root=Path(os.environ['PROJECT'])
sys.path.insert(0,str(root/'src'))


from study55 import scan
import numpy as np
class StepRecorder:
    """Observer for scoring only. Do not inject state into the policy."""
    def __init__(self,env):
        self.env=env
        self.unwrapped=env.unwrapped
        self.actual=[]
    def reset(self):
        return self.env.reset()
    def step(self,action):
        result=self.env.step(action)
        p=result[0]['policy']
        if all(key in p for key in ('follow1_pos','follow2_pos')):
            arms=[p[key].reshape(size,-1)[:,:7] for key in ('follow1_pos','follow2_pos')]
            self.actual.append(torch.cat(arms,1).cpu().numpy().copy())
        return result
tag=os.environ['STUDY_TAG']
gpu=int(args.device.split(':')[-1])
def read_when_ready(suffix):
    p=root/'logs'/(tag+suffix)
    for _ in range(2400):
        if p.exists():return json.loads(p.read_text())
        if (root/'logs'/(tag+'_stop')).exists():raise RuntimeError('study aborted')
        time.sleep(2)
    raise TimeoutError(str(p))

def schedule():
    study=json.loads((root/'logs'/'v53b_plan.json').read_text())
    support=read_when_ready('_plan.json')
    from study51 import digest
    assert digest(root/'logs'/'v53b_plan.json')==support['root']
    for j in support['jobs']+[a for a in study['jobs'] if a['split']=='test']:
        if j['gpu']!=gpu:continue
        d=root/'runs'/j['name']
        flag=root/'logs'/(j['name']+'.exit')
        if d.exists():
            assert flag.read_text().strip()=='0' and (d/'results.json').is_file()
            continue
        if j['split']=='test':
            ready=read_when_ready('_test.json')
            assert all(digest(root/path)==code for path,code in ready['sha'].items())
        yield j
size=10
env=build_eval_gym_env('sort_blocks',dict(enable_cameras=True,enable_recording=False,
    num_envs=size,policy_config=dict(instruction='sort the blocks')),headless=True,device=args.device).gym_env
try:
    for j in schedule():
        if j['split']=='dev':from stress55 import rollout
        else:from trial55 import rollout
        name=j['name']
        assert name.replace('_','').isalnum() and str(j['gpu'])==args.device.split(':')[-1]
        os.environ.update(RUN=name,CROSS43='bench50',SEEDS44=','.join(map(str,j['seeds'])),
                          VAR44=j['label'],CASES44='clean',CAMERA_CHECK='1',BATCH43=str(size))
        d=root/'runs'/name
        d.mkdir()
        print('BEGIN',time.ctime(),name,j['seeds'],flush=True)
        log=root/'logs'/(name+'.log')
        flag=root/'logs'/(name+'.exit')
        with log.open('x') as stream:
            try:
                policy=RobotClosedloopPolicy(RobotPolicyConfig(ee_pose_normalize=False,action_horizon=5,
                    action_chunk_length=5,interpolation_multiplier=1))
                with contextlib.redirect_stdout(stream),torch.inference_mode():
                    recorder=StepRecorder(env)
                    rollout(recorder,policy,d,j)
                    if recorder.actual:
                        np.save(d/'measured.npy',np.stack(recorder.actual))
                    del recorder
                assert (d/'brick_xyz.npy').is_file()
                del policy
            except BaseException:
                traceback.print_exc(file=stream)
                flag.write_text('1\n')
                raise
        flag.write_text('0\n')
        gc.collect()
        torch.cuda.empty_cache()
        print('END',time.ctime(),name,flush=True)
except BaseException:
    traceback.print_exc()
    (root/'logs'/(tag+f'_lane{gpu}.error')).write_text(traceback.format_exc())
    raise
finally:
    env.close()
    app.close()
