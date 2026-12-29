"""Read-only physical follow-up to the A/B runs. Do not import into a policy."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from baseline62 import SEEDS, digest, save
from measure57 import xyz
from score51 import _tcp


def delta(a, b):
    def rot(x):
        return Rotation.from_euler("xyz", x[:,3:6])
    return np.column_stack([
        1000*np.linalg.norm(a[:,:3]-b[:,:3],axis=1),
        (rot(a).inv()*rot(b)).magnitude()*180/np.pi,
        np.abs(a[:,6]-b[:,6]),
        1000*np.linalg.norm(_tcp(a)-_tcp(b),axis=1)])


def length(bits):
    edges = np.flatnonzero(np.diff(np.r_[False, bits, False].astype(int)))
    return int(max([0]+list(edges[1::2]-edges[::2])))


def physical(path, rows):
    result = []
    for batch in sorted({r["batch"] for r in rows}):
        root = path/(batch+"_sort")
        cfg = json.loads((root/"config.json").read_text())
        with np.load(root/"state.npz") as data:
            ob, arm, native = data["objects"], data["arm"], data["success"]
        for r in [r for r in rows if r["batch"] == batch]:
            i = r["slot"]
            assert cfg["job"]["seeds"][i] == r["seed"]
            hit = np.flatnonzero(native[:,i].reshape(-1))
            v = dict(seed=r["seed"], first_hit=int(hit[0])+1 if len(hit) else None,
                     last_hit=int(hit[-1])+1 if len(hit) else None, pieces={})
            for c,color in enumerate(["red","yellow","green"]):
                paper = "pink" if c==0 else color
                b = ob[:,i,cfg["objects"].index(color+"_brick")]
                p = ob[:,i,cfg["objects"].index(paper+"_paper")]
                hand = arm[:,i,:7] if c==1 else arm[:,i,7:]
                center = xyz(b,.020)
                z = (center[:,2]-center[19,2])*1000
                gap = np.linalg.norm(_tcp(hand)-center,axis=1)*1000
                start = 20+140*c
                win = slice(start+70,start+160)
                held = (z[win]>=20)&(gap[win]<40)
                streak = length(held)

                crossings = np.flatnonzero(np.diff(np.r_[False,held,False].astype(int))).reshape(-1,2)
                intervals = [[int(start+71+a),int(start+70+b)] for a,b in crossings]
                assert streak == max([0]+[b-a+1 for a,b in intervals])
                end = np.abs(b[-25:,:3]-p[-25:,:3]).max(axis=0)
                speed = np.linalg.norm(b[-25:,7:10],axis=1).max()
                prev = r["pieces"][color]
                causes = []
                for j,threshold in enumerate([.08,.12,.04]):
                    if end[j]>=threshold:
                        causes.append("xyz"[j])
                if speed>=.5: causes.append("speed")
                if prev["drift"]>5: causes.append("drift")
                if not prev["released"]: causes.append("release")
                assert bool(causes) == (not prev["passed"])
                v["pieces"][color] = dict(longest=streak, max_height_mm=float(z[win].max()),
                    end_pickup_step=start+115, height_end_pickup_mm=float(z[start+114]),
                    intervals=intervals, gap_end_pickup_mm=float(gap[start+114]),
                    max_error_mm=(end*1000.).tolist(),
                    max_speed=float(speed), failure=causes)
            result.append(v)
    assert [r["seed"] for r in result] == SEEDS
    return result


def bridge(rows, result, radius):
    """Additional post hoc check, conditional on original two-window evidence."""
    assert len(rows) == len(result) and 1 <= radius <= 15
    passed, misses = [], []
    for row, sample in zip(rows, result):
        assert row["seed"] == sample["seed"]
        if not row["strict"]:
            continue
        failed = []
        for color, piece in sample["pieces"].items():
            end = piece["end_pickup_step"]
            if not any(a <= end-radius+1 and b >= end+radius for a,b in piece["intervals"]):
                failed.append(color)
        if failed:
            misses.append(dict(seed=row["seed"], colors=failed))
        else:
            passed.append(row["seed"])
    return dict(n=len(passed), passed=passed, missed=misses)


def summarize(path, name):
    root = path/(name+"_report")
    rows = json.loads((root/"episodes.json").read_text())
    result = physical(path, rows)
    with np.load(root/"packets.npz") as pack:
        keys = ["actor_decoded","rule_modified","command_sent","state_measured"]
        arrays = [pack[k][...,7:] for k in keys]
        valid = pack["actor_valid"][...,7]
        assert all(np.isfinite(a[valid]).all() for a in arrays)
        def stats(a,b,scope):
            d = delta(a[scope],b[scope])
            return dict(n=len(d),mean=d.mean(0).tolist(),p95=np.quantile(d,.95,axis=0).tolist())
        after = valid & np.isin(pack["stage"][:,:,1,None],["lift","check"])
        scopes = {"all":valid, "fifth":valid & (np.arange(5)==4), "lift_check":after}
        edges = {k: {effect:stats(a,b,mask) for effect,a,b in zip(
                 ["task","safety","tracking"],arrays,arrays[1:])} for k,mask in scopes.items()}
        jaw = {k:a[:,72,3,6].tolist() for k,a in zip(keys,arrays)}
    return dict(rows=result, motion=edges, jaw364=jaw,
                bridge={str(k):bridge(rows,result,k) for k in (5,10,15)})


if __name__ == "__main__":
    base = Path("runs")
    doc = json.loads((base/"v055b_comparison.json").read_text())
    summary = {}
    for mode,part in doc.items():
        tag = part["tag"]
        assert digest(base/(tag+"_report")/"summary.json") == part["summary"]
        summary[mode] = summarize(base,tag)
        print(mode, summary[mode]["motion"]["all"]["tracking"])
    save(base/"v055_motion.json",summary)
