"""Retrospective, open-loop comparisons on the complete G6Half history.

Each call sees just its original packet boundary. No alternative is fed back.
Position probes refer to the dispatched coordinates, never a simulated block
pose. The historical hand and jaw events only index already computed outputs.
"""
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np


HISTORY = "v056_pair109"
FIT = "v056_fit112"
SEEDS = (3072, 3073)
GROUPS = ("G6Half", "T12", "N12", "R12", "D12", "G6", "D0")
KEYS = ("robot", "prev", "views", "ids", "skills", "goals")
FILES = ("config.json", "state.npz", "deployed.npz")


def _manifest():
    from protocol112 import artifact, digest, ROOT, PRIOR
    from policy112 import key

    assert digest(ROOT/"runs/research"/HISTORY/"plan.json") == PRIOR[HISTORY]
    history = artifact(HISTORY, "verify")
    fitted = artifact(FIT, "fit")
    assert len({r["job"] for r in history["records"]}) == 16
    panels = {r["job"]: r for r in history["records"] if "_G6Half_" in r["job"]}
    assert len(history["records"]) == 16
    assert set(panels) == {f"{HISTORY}_G6Half_{s}_{i}" for s in SEEDS for i in range(2)}
    roots = set(history["statistics"]["seeds"])
    assert len(roots) == 20
    models = {}
    for s in SEEDS:
        models[s] = {}
        for group in (*GROUPS, "C101"):
            k = key(group, s)
            source = {"C101":"v056_fit97", "G6":"v056_fit107",
                      "G6Half":"v056_fit107"}.get(group, FIT)
            assert fitted[k]["source"] == source
            models[s][group] = dict(policy=group, training=s, use="one", recovery=False,
                fallback=True, dir=source, key=k, weights=fitted[k]["sha"])
    return panels, roots, models


def inputs():
    """All traces, receipts and checkpoint dependencies relative to project root."""
    from original90 import AUTHOR, FILES as author_files
    from protocol112 import receipts

    panels, _, models = _manifest()
    paths = set(receipts(HISTORY, "verify") + receipts(FIT, "fit"))
    paths.update(str(AUTHOR/f) for f in author_files)
    paths.update("src/"+s+".py" for s in ("shadow115", "test_shadow115", "live113",
                 "policy112", "pick51", "sensor65", "score51", "trace87"))
    paths.update(f"runs/{name}/{f}" for name in panels for f in FILES)
    paths.update(f"weights/{j['dir']}/{j['key']}.pt"
                 for by_group in models.values() for j in by_group.values())
    return sorted(paths)


def _source(record, name):
    b = (Path("runs")/record["job"]/name).read_bytes()
    if hashlib.sha256(b).hexdigest() != record["source"][name]:
        raise ValueError(f"input drift: {record['job']}/{name}")
    return b


def _predict(actor, obs, i, step, torch):
    """Copy inputs so no actor can change another actor's observations."""
    x = {k:torch.tensor(obs[k][:, i], dtype=torch.long if k in ("ids", "skills")
                        else torch.float32) for k in KEYS}
    y, ref, _, _, _ = step(actor, x, None, "one")
    return y.numpy(), ref.numpy()


def _project(last, raw, wrist, project):
    """Each arm pair starts from the historical last *issued* wrist command."""
    assert raw.shape == (len(last), 5, 14) and last.shape[1:] == (14,)
    return np.stack([project(previous.copy(), decoded)[0]
                     for previous, decoded in zip(last, wrist(raw))])


def _history(arm, row):
    from score51 import _tcp
    from trace87 import rising

    gap = np.linalg.norm(_tcp(arm[:, :7]) - _tcp(arm[:, 7:]), axis=1)*1000.
    near = np.flatnonzero(gap < 105.)
    at = int(gap.argmin())+1
    first = int(near[0])+1 if near.size else None
    crossing = rising(arm[:, 13], 20, 290)
    assert crossing is not None and crossing+1 == row["red"]["crossing"]
    assert at == row["min_step"] and at >= 21 and abs(float(gap.min())-row["min_mm"]) < .001
    assert len(near) == row["near"] and (first is None or first >= 26)
    return dict(seed=row["seed"], training=row["training"], min_step=at, min_mm=float(gap.min()),
                near=len(near), first=first, crossing=int(crossing)+1,
                near_packets=int((gap[20:].reshape(114,5)<105.).any(1).sum()))


def _probes(row):
    # The step and the endpoint coincide for s60, s65 and s70. For a measured
    # event we record both. The pre-entry probe ends before the first at-risk packet.
    probes = dict(s60=60, s65=65, s70=70, closing=row["crossing"], closest=row["min_step"])
    if row["first"] is not None:
        probes.update(entry=row["first"], before_entry=((row["first"]-1)//5)*5)
    return probes


def _summary(cmd, goal, probes):
    """All positions are decoded TCP. Public action steps 21..590 are one-based."""
    assert cmd.shape == (114,5,14) and goal.shape == (2,) and np.isfinite(cmd).all()
    gap = np.linalg.norm(cmd[:, :, :3]-cmd[:, :, 7:10], axis=-1)*1000.
    cells = {}
    for label, t in probes.items():
        assert 21 <= t <= 590
        i, j = divmod(t-21, 5)
        v = dict(step=t, end=25+i*5, mm=float(gap[i,j]), min_mm=float(gap[i].min()),
                 first_mm=float(gap[i,0]), last_mm=float(gap[i,-1]))
        if label in ("s60","s65","s70","closing"):
            err = np.linalg.norm(cmd[i,:,7:9]-goal, axis=-1)*1000.
            v.update(xy_mm=float(err[-1]), at_xy_mm=float(err[j]))
        cells[label] = v
    return dict(min_mm=float(gap.min()), at=int(gap.argmin())+21,
                n_near=int((gap<105.).any(1).sum()), by_step=cells)


def _panel(record, actors, original):
    from sensor65 import measurements, tcp, wrist
    from pick51 import project
    from live113 import audited_step
    import torch

    job = json.loads(_source(record, "config.json"))["job"]
    assert job["run"] == record["job"] and job["policy"] == "G6Half"
    assert all(job[k] == original[k] for k in ("training","weights","dir","key"))
    assert job["use"] == "one" and job["fallback"] and not job["recovery"]
    assert job["seeds"] == [r["seed"] for r in record["rows"]] and len(set(job["seeds"])) == 10
    with np.load(BytesIO(_source(record, "state.npz")), allow_pickle=False) as st:
        arm, cmd = st["arm"], st["commands"]
    with np.load(BytesIO(_source(record, "deployed.npz")), allow_pickle=False) as z:
        obs = {k:z[k] for k in KEYS}
        raw, base, sent, decoded = z["raw"], z["affine"], z["sent"], z["decoded"]
    assert raw.shape == base.shape == sent.shape == decoded.shape == (10,114,5,14)
    assert arm.shape == cmd.shape == (590,10,14)
    assert all(a.shape[:2] == (10,114) and np.isfinite(a).all() for a in obs.values())
    def packets(a):
        return a.swapaxes(0,1).reshape(10,118,5,14)
    np.testing.assert_array_equal(packets(cmd)[:,4:],sent)
    np.testing.assert_allclose(wrist(raw),decoded,atol=1.e-7,rtol=0.)
    robot, prev = measurements(packets(arm)[:,3:-1], packets(cmd)[:,3:-1])
    for k, expected in (("robot",robot),("prev",prev)):
        np.testing.assert_allclose(obs[k],expected,atol=1.e-6,rtol=0.)
    np.testing.assert_array_equal(obs["ids"][:,:54,1],np.tile(np.arange(1,55),(10,1)))
    red = obs["goals"][:,0,1,:2]
    np.testing.assert_array_equal(obs["goals"][:,:54,1,:2],np.repeat(red[:,None],54,axis=1))
    # First certify the full archived control chain. Reprojecting CPU logits
    # across library versions is a separate diagnostic: a tiny perturbation
    # can change a discrete safety decision.
    errors = dict(raw=0., ref=0., archived_sent=0., cpu_sent=0., cpu_changed_packets=0)
    rows = []
    for group in GROUPS:
        actions = np.empty_like(raw)
        projected = np.empty_like(sent)
        for i in range(114):
            last = cmd[19+5*i]
            y, r = _predict(actors[group],obs,i,audited_step,torch)
            assert y.shape == r.shape == (10,5,14) and np.isfinite(y).all()
            p = _project(last,y,wrist,project)
            if group == "G6Half":
                old = np.stack([project(prev.copy(),candidate)[0]
                                for prev,candidate in zip(last,decoded[:,i])])
                for k,a,b,tol in (("raw",y,raw[:,i],1.e-4), ("ref",r,base[:,i],1.e-5),
                                  ("archived_sent",old,sent[:,i],1.e-7)):
                    np.testing.assert_allclose(a,b,atol=tol,rtol=0.,equal_nan=False)
                    errors[k] = max(errors[k],float(np.abs(a-b).max()))
                diff = np.abs(p-sent[:,i]).max(axis=(1,2))
                errors["cpu_sent"] = max(errors["cpu_sent"],float(diff.max()))
                errors["cpu_changed_packets"] += int((diff>1.e-4).sum())
            actions[:,i] = y
            projected[:,i] = p
        if group == "G6Half":
            for k,r in enumerate(record["rows"]):
                assert r["training"] == original["training"] and r["targets"][0]
                assert r["group"] == "G6Half"
                rows.append(dict(**_history(arm[:,k], r), job=record["job"], models={}))
        issued_tcp = tcp(projected)
        for k,row in enumerate(rows):
            probes = _probes(row)
            row["models"][group] = dict(raw=_summary(actions[k],red[k],probes),
                                        sent=_summary(issued_tcp[k],red[k],probes))
    return rows, dict(job=record["job"], packets=1140, errors=errors,
                      source={k:record["source"][k] for k in FILES})


def run():
    """Return JSON-compatible diagnostics, never a simulated intervention score."""
    import torch
    from live113 import load_actor

    torch.set_num_threads(2)
    panels, roots, models = _manifest()
    rows, batches = [], []
    with torch.inference_mode():
        for seed in SEEDS:
            actors = {g:load_actor(models[seed][g]) for g in GROUPS}
            for i in range(2):
                batch = panels[f"{HISTORY}_G6Half_{seed}_{i}"]
                samples, evidence = _panel(batch, actors, models[seed]["G6Half"])
                batches.append(evidence)
                rows.extend(samples)
            del actors
    assert len(rows) == 40 and {(r["seed"],r["training"]) for r in rows} == {
        (l,s) for l in roots for s in SEEDS}
    assert sum(bool(r["near"]) for r in rows) == 9
    worst = min(rows, key=lambda r:r["min_mm"])
    assert (worst["seed"],worst["training"],worst["min_step"]) == (115238911,3073,380)
    out = dict(history=HISTORY, groups=list(GROUPS), packets=4560, near_episodes=9,
               rows=rows, batches=batches,
               weights={f"{g}_{s}":j["weights"] for s,d in models.items() for g,j in d.items()})
    json.dumps(out,allow_nan=False)
    return out
