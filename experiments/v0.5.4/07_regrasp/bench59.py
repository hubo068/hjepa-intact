"""Run the unchanged 30 Hz V054 harness with an isolated controller per trial."""
import os
from pathlib import Path
from unittest.mock import patch
from study51 import save,digest
from bench58 import run as execute

def run(env,policy,d,j,task):
    assert task=='sort_blocks'
    sources=d.parent.parent/'src'
    save(d/'code59.json',{p.name:digest(p) for p in sources.glob('*59.*') if p.is_file()})
    if j.get('reference'):
        if j.get('plus'):
            import focus59
            from retryplus59 import Retry
            from gripplus59 import GripPlus59
            with patch.object(focus59,'Retry',Retry),patch.object(focus59,'Grip59',GripPlus59):
                return focus59.run(env,policy,d,j,task)
        from focus59 import run as focus
        return focus(env,policy,d,j,task)
    if j['mode']=='capture':
        return execute(env,policy,d,j,task)
    import clearance58,controller58
    from controller59 import Controller
    assert j['clearance'] and j['packets']==118 and j['time']=='base' and j['fix']=='both'
    os.environ.update(SOURCE59=j['source'],SD59=str(j['sd']))
    with patch.object(clearance58,'Controller',Controller),patch.object(controller58.Worker,'program','worker59.py'):
        if j.get('plus'):
            import controller59
            from retryplus59 import Retry
            from gripplus59 import GripPlus59
            with patch.object(controller59,'Retry',Retry),patch.object(controller59,'Grip59',GripPlus59):
                return execute(env,policy,d,j,task)
        return execute(env,policy,d,j,task)
