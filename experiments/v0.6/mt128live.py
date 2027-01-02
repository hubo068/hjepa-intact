"""MT128 inference on three Isaac tasks, without simulator truth on the policy path.

The action model runs on a 20 Hz representation.  Every 5 ticks of the 30 Hz
simulator its plan is resampled for the next 5 controls only. Replanning
discards the rest of the 20 Hz plan. Crossing domains preserves relative
displacements and local rotations, without assuming calibrated extrinsics.
"""
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import calibrate65 as cal
import mt128 as m
from mt128 import T, W, require

TASKS = ("sort_blocks","fruits_to_basket","buttons_contact")
SEED = m.SEEDS[0]
OUT = "weights/v06_mt128"
STAGES = {"dev":"v06_mtdev128","pair":"v06_mtpair128"}
PACKETS = 118
N = 10
# Grid times at or preceding the nominal 20 Hz history. No rounding to a future sensor.
LAG = np.array([6,5,3,2,0])
PREV = np.array([8,6,5,3,2])
VISION_LAG = (LAG+4)//5


def roots(stage,task):
    require(stage in STAGES and 0<=task<3,"layout group")
    draws = random.Random(612800+task).sample(range(170000000+task*1000000,171000000+task*1000000),2*N)
    return draws[:N] if stage=="dev" else draws[N:]


def jobs(stage,out):
    require(stage in STAGES,"unknown stage")
    out = Path(out)
    manifest = T.read(out/"fit.json")
    require(manifest["norm"]==T.sha(out/"norm.json"),"normalization drift")
    work = []
    for t,task in enumerate(TASKS):
        groups = ["MT3"] if stage=="dev" else list(m.KINDS)
        random.Random(612805+t).shuffle(groups)
        for group in groups:
            name = m.key(SEED,48,group,t)
            rec = manifest["models"][name]
            require(rec["sha"]==T.sha(out/(name+".pt")) and rec["seed"]==SEED and
                    rec["group"]==group and m.TASKS[t] in rec["tasks"],"wrong checkpoint")
            work.append(dict(run=f"v06_mt128_{stage}_{t}_{group}",stage=stage,task=task,
                        task_id=t,policy=group,training=SEED,key=name,weights=rec["sha"],
                        norm=manifest["norm"],seeds=roots(stage,t),mode="sort",
                        packets=PACKETS,extend=True,every=10))
    return work


def files(stage,out):
    paths = ["src/"+k+".py" for k in (*m.CODE,"mt128live","mt128probe","mt128audit",
             "test_mt128live","calibrate65","sensor65","isolate65","baseline62","bench57",
             "bench44","interface57","fixsensor57","measure57","score51","score65",
             "auditbase62","motion64","labels60","pick51","sort04","control43","study51")]
    return sorted(set(paths+["cache/v055c/dino65.pt",OUT+"/fit.json",OUT+"/norm.json"]+
                      [OUT+"/"+j["key"]+".pt" for j in jobs(stage,out)]))


def read_norm(out, digest):
    path = Path(out)/"norm.json"
    require(T.sha(path)==digest,"normalizer hash")
    data = T.read(path)
    require(set(data)==set(W.NORM)|{"anchor"},"normalizer keys")
    norm = {k:np.asarray(v,dtype=np.float32) for k,v in data.items()}
    require(all(v.shape==(14,) and np.isfinite(v).all() for v in norm.values())
            and (norm["ss"]>0).all() and (norm["astd"]>0).all(),"invalid norm")
    return norm


def inputs(t, measured, issued, views, norm, task):
    """Get pre-action input by timestamp. Arrays start at control step 1."""
    require(t>=20 and t%5==0 and 0<=task<3 and len(views)>t//5 and
            min(len(measured),len(issued))>=t,"incomplete history")
    hand = np.stack([measured[t-i-1] for i in LAG],1)
    hist = np.stack([measured[t-i-1] for i in PREV],1)
    prev = np.stack([issued[t-i-1] for i in LAG],1)
    # Identity of the 20th step is shared by every call in this episode.
    anchor = np.asarray(measured[19])
    now = hand[:,-1].copy()
    n = len(now)
    require(hand.shape==hist.shape==prev.shape==(n,5,14),"arm history")
    def retarget(x):
        return cal.transfer(x,anchor,norm["anchor"],"sim","real").astype(np.float32)
    state = retarget(hand)
    s0 = state[:,-1]
    def centered(x):
        return ((W.encode(s0,x)-norm["am"])/norm["astd"]).astype(np.float32)
    previous = centered(retarget(prev))
    # Visual encoder available once per packet. Use only past packets at each grid time.
    dino = np.stack([views[t//5-i] for i in VISION_LAG],1).astype(np.float32)
    require(dino.shape==(n,5,3,384),"camera channels")
    x = dict(dino_seq=dino, state_seq=(state-norm["sm"])/norm["ss"],
             valid_seq=np.ones((n,5),dtype=bool),task=np.full(n,task,np.int64),
             time_seq=np.tile((-LAG/30).astype(np.float32),(n,1)),
             prev_action=previous,history=centered(retarget(hist)),tracking=previous-centered(state))
    require(set(x)==set(m.X.OBS) and all(np.isfinite(v).all() for v in x.values()),"causal schema")
    return x,s0,now


def decode(mu,s0,now,norm):
    require(mu.shape==(len(now),5,14) and np.isfinite(mu).all(),"output packet")
    raw = W.decode(s0,mu*norm["astd"]+norm["am"])
    plan = cal.transfer(raw,s0,now,"real","sim")
    sent = cal.resample_plan(now,plan,20,30,5)
    return raw,plan,sent


def fruit_metadata(core):
    """Read scoring configuration, never hand object names or positions to the actor."""
    manager = core.termination_manager
    key = next(t for t in manager.active_terms if "success" in t)
    cfg = manager.get_term_cfg(key)
    params = cfg.params
    targets = [a.name for a in params.get("object_cfgs",())]
    basket = getattr(params.get("basket_cfg"),"name",None)
    return dict(targets=targets,basket=basket,keys=list(params))


class DropTrace:
    """Like bench57's success observer, suppress reset only in the extended rollout."""
    key="any_object_dropped"

    def __init__(self,manager):
        self.manager=manager
        self.rows=[]
        self.active=self.key in manager.active_terms
        if self.active:
            cfg=manager.get_term_cfg(self.key)
            self.original=cfg.func
            cfg.func=self.observe
            manager.set_term_cfg(self.key,cfg)

    def observe(self,env,**params):
        import torch
        flags=self.original(env,**params)
        self.rows.append(flags.detach().cpu().numpy().copy())
        return torch.zeros_like(flags)

    def close(self):
        if self.active:
            cfg=self.manager.get_term_cfg(self.key)
            cfg.func=self.original
            self.manager.set_term_cfg(self.key,cfg)

    def array(self):
        require(len(self.rows)==(PACKETS*5 if self.active else 0),"drop term tick count")
        return np.asarray(self.rows,dtype=bool).reshape(-1,N)


def execute(env,policy,d,j,dino):
    import time
    import torch
    import bench57
    import sensor65
    from baseline62 import PolicyTap, StepTap
    require(d.name==j["run"] and j["packets"]==PACKETS and j["extend"] and
            j["task"]==TASKS[j["task_id"]],"job changed")
    root = d.parent.parent
    path = root/OUT
    norm = read_norm(path,j["norm"])
    net = m.read_checkpoint(path,j["key"],j["training"],j["policy"],j["weights"])
    device = env.unwrapped.device
    # Keep the FP32 actor comparable to independent CPU replay even if Kit
    # enabled TF32. The frozen DINO input path explicitly uses bf16.
    torch.backends.cuda.matmul.allow_tf32=False
    net.to(device)
    proxy = PolicyTap(policy)
    sim = StepTap(env)
    if j["task_id"]==1:
        T.write(d/"fruit.json",fruit_metadata(env.unwrapped))
    obs, sent, cams, base = [], [], [], []
    states = bench57.armstate
    record = []
    def armstate(*args,**kwargs):
        result = states(*args,**kwargs)
        obs.append(result.copy())
        scene = env.unwrapped.scene
        base.append((scene.articulations["robot"].data.body_pos_w[:,0]-scene.env_origins).cpu().numpy().copy())
        return result

    class Controller:
        def __init__(self,folder,settings,home,dt,gpu):
            require(folder==d and abs(dt-1/30)<1e-7,"unexpected clock")
            # bench57 constructs the controller only after all per-slot resets.
            nonlocal drop
            drop=DropTrace(env.unwrapped.termination_manager)

        def close(self):
            drop.close()

        def act(self,q,frames,last):
            n = len(frames)
            require(n==N and len(obs)==5*q+1,"clock or reset drift")
            if q==PACKETS:
                return np.zeros((n,5,14)), [{} for _ in frames]
            start = time.monotonic()
            rgb = [sensor65.small(im) for frame in frames for im in frame[1]]
            cams.append(sensor65.visual(dino,rgb,device))
            if q:
                sent.extend(np.stack(proxy.sent[-n:]).transpose(1,0,2))
            if q<4:
                return np.zeros((n,5,14)), [{} for _ in frames]
            require(len(sent)==5*q,"command clock")
            np.testing.assert_allclose(last,sent[-1],atol=1.e-6,rtol=0)
            np.testing.assert_allclose(np.stack([r[0] for r in frames]),obs[-1],atol=1.e-6,rtol=0)
            x,s0,now = inputs(q*5,obs[1:],sent,cams,norm,j["task_id"])
            mu = net(**{k:torch.as_tensor(v,device=device) for k,v in x.items()})[0].cpu().numpy()
            raw,plan,request = decode(mu,s0,now,norm)
            record.append(dict(mu=mu,raw20=raw,sim20=plan,sim30=request.copy(),
                               latency_ms=(time.monotonic()-start)*1000))
            return request,[{"packet":q,"group":j["policy"]} for _ in frames]

    def resolver(name):
        require(name=="sort57","unexpected controller import")
        return SimpleNamespace(Controller=Controller)

    drop=None
    with patch.object(bench57,"importlib",SimpleNamespace(import_module=resolver)), \
            patch.object(bench57,"armstate",armstate):
        bench57.run(sim,proxy,d,dict(j,policy={"group":j["policy"]}),j["task"])
    native = torch.stack(sim.native).cpu().numpy()
    sent = np.stack(proxy.sent).reshape(PACKETS,N,5,14).transpose(0,2,1,3).reshape(-1,N,14)
    require(len(record)==PACKETS-4 and len(cams)==PACKETS and len(native)==590,"missing actions")
    with (d/"network.npz").open("xb") as f:
        np.savez_compressed(f,views=np.stack(cams),native=native,sent=sent,base=np.stack(base[1:]),
                            dropped=drop.array(),
                            **{k:np.stack([r[k] for r in record]) for k in record[0]})
