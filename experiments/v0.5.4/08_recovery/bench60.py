"""Run the existing clock, sensors, projection and task with an isolated controller."""
from pathlib import Path
from unittest.mock import patch
from study51 import digest,save
from bench58 import run as execute


def run(env,policy,d,j,task):
    assert task=="sort_blocks"
    save(d/"code60.json",{p.name:digest(p) for p in (d.parent.parent/"src").glob("*60.*") if p.is_file()})
    if j["op"]=="capture":
        return execute(env,policy,d,j,task)
    if j["op"]=="branches":
        from branch60 import run as branch
        return branch(env,policy,d,j,task)
    import clearance58,controller58,controller59
    from collect60 import Capture60, Worker60
    from gripplus59 import GripPlus59
    if j["op"]=="collect":
        controller=Capture60
    else:
        from online60 import Online60
        controller=Online60
    with patch.object(controller,"core",env.unwrapped), patch.object(clearance58,"Controller",controller), \
         patch.object(controller58,"Worker",Worker60), patch.object(controller59,"Grip59",GripPlus59):
        return execute(env,policy,d,j,task)
