"""Dispatch isolated pilots, live collection and full-length branch evaluations."""
from study51 import digest,save
from unittest.mock import patch

def run(env,policy,d,j,task):
    save(d/"code61.json",{p.name:digest(p) for p in (d.parent.parent/"src").glob("*61.*") if p.is_file()})
    if j["op"]=="capture":
        from bench58 import run
    elif j["op"]=="guardcheck":
        from crossing61 import run
    elif j["op"]=="pilot":
        from pilot61 import run
    elif j["op"]=="finish":
        from finish61 import run
    else:
        assert j["op"]=="record"
        import clearance58,controller58,controller59
        from collect60 import Worker60
        from gripplus59 import GripPlus59
        from live61 import Live61
        from bench58 import run
        with patch.object(Live61,"core",env.unwrapped),patch.object(clearance58,"Controller",Live61), \
             patch.object(controller58,"Worker",Worker60),patch.object(controller59,"Grip59",GripPlus59):
            return run(env,policy,d,j,task)
    return run(env,policy,d,j,task)
