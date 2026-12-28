"""Replay independent checks of the logged official WebSocket feedback loop."""
import json
import re
import sys
from pathlib import Path
import numpy as np

def episode_end(txt,limit,n):
    """The environment may terminate or truncate earlier than eval's step cap."""
    ends=re.findall(r"\[episode\] finished #1 reason=(\w+) ep_steps=\[(\d+)\]",txt)
    totals=re.findall(r"eval finished: bimanual_sort_blocks_eval episodes=1 steps=(\d+)",txt)
    if len(ends)!=1 or len(totals)!=1:
        raise ValueError("expected exactly one complete official episode")
    reason,count=ends[0]
    steps=int(count)
    if steps!=int(totals[0]) or not (0<steps<=limit) or n!=(steps+4)//5:
        raise ValueError("official step counts, limit and number of observation queries disagree")
    return steps,reason

def audit(root):
    read=lambda name: json.loads((root/name).read_text(encoding="utf8"))
    cfg=read("robot04.json")
    p=cfg["policy_config"]
    assert cfg["num_envs"]==cfg["num_episodes"]==p["interpolation_multiplier"]==1
    assert p["action_horizon"]==p["action_chunk_length"]==5
    assert p["model_address"]=="127.0.0.1"
    txt=(root/"evaluation.log").read_text(encoding="utf8",errors="replace")
    assert "sort_blocks" in txt and "RobotClosedloopPolicy" in txt
    for msg in ("Inference failed","Server error","Invalid response shape"):
        assert msg not in txt,msg
    summary=read("official.json")
    assert summary["connections"]==1 and summary["exit_code"]==0
    assert not summary["inference_errors"] and summary["images_ok"]
    count=re.search(r"Success rate:\s+[\d.]+%\s+\((\d+)/(\d+)\)",txt)
    assert count and count.group(2)=="1"
    rows=[json.loads(s) for s in (root/"feedback.jsonl").read_text().splitlines()]
    n=len(rows)
    assert n==summary["queries"]>=2 and [r["index"] for r in rows]==list(range(n))
    steps,reason=episode_end(txt,cfg["max_steps"],n)
    s=np.array([r["observation"] for r in rows])
    u=np.array([r["sent"] for r in rows])
    assert s.shape==(n,14) and u.shape==(n,5,14)
    assert np.isfinite(u).all() and np.isfinite(s).all()
    assert all(r["shapes"]==[[720,1280,3],[480,640,3],[480,640,3]] for r in rows)
    assert np.min([r["rgb_std"] for r in rows[1:]])>1
    x=[0,1,2,7,8,9]
    d=np.diff(s[:,x],axis=0)
    changes=np.max(abs(d),axis=1)
    assert np.any(changes>1e-5)
    increments=np.diff(u.reshape(-1,14)[:,x],axis=0,prepend=s[0:1,x])
    assert abs(increments).max()<.021001
    assert abs(np.diff(increments,axis=0)).max()<.017001
    assert u[:,:,[6,13]].min()>=0. and u[:,:,[6,13]].max()<5.71718
    tracking=np.linalg.norm((s[1:,x]-u[:-1,-1,x]).reshape(-1,2,3),axis=2).max(axis=1)*1000
    error_lines=[line[:300] for line in txt.splitlines() if "[Error]" in line or "Traceback (" in line]
    return dict(official_success=int(count.group(1)),trials=1,step_limit=cfg["max_steps"],
           steps=steps,reason=reason,closed_loop_verified=True,
           initial_wrapper_verdict=summary["closed_loop_verified"],
           queries=n,returned_actions=n*5,successive_observations=n-1,
           feedback_changes_over_0p01mm=int(sum(changes>1e-5)),
           max_feedback_change_axis_mm=float(changes.max()*1000),
           command_step_axis_max_mm=float(abs(increments).max()*1000),
           measured_minus_prior_endpoint_p95_mm=float(np.percentile(tracking,95)),
           shapes=rows[0]["shapes"],minimum_rgb_std=np.min([r["rgb_std"] for r in rows],axis=0).tolist(),
           logged_error_count=len(error_lines),error_examples=error_lines[:3])

if __name__=="__main__":
    root=Path(sys.argv[1])
    result=audit(root)
    (root/"feedback_check.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
