"""CPU-only description of both takes, including the failed post-step tolerance.

The original run stays blocked. The position supplied to Isaac and the resulting
post-physics displacement are different observations. Neither is substituted.
"""
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import shift_trial as old
from hl_trial import BASE, ROOT, output, read, runner, save, sealed, sha

KEY = "v057_shift_audit"
PARENT = "7e638a4f83865ea3a202e9c1c2455b32d85c843bf1ec80387dbff35b9cc87e69"
SOURCE = BASE/old.KEY
REPAIR = BASE/KEY
PROOFS = ("plan.json","state.json","events.json")


def accepted_files():
    with runner.lock(SOURCE/"run.lock"), runner.lock(SOURCE/"worker.lock"):
        plan,state = runner.load(SOURCE,PARENT)
        assert state["status"] == "blocked" and state["active"] is None and state["owner"] is None
        assert set(state["accepted"]) == {"unit","pilot","fit","c","r12"}
        assert state["attempts"][-1]["result"] == "failed" and len(state["attempts"]) == 6
        paths = [SOURCE/name for name in PROOFS]
        events = read(SOURCE/"events.json")
        assert events[-1]["completed"] == 5 and events[-1]["version"] == PARENT
        assert all(e["run_id"] == old.KEY for e in events)
        for task in plan["tasks"]:
            k = task["id"]
            d = SOURCE/"attempts"/k/"1"
            r = read(d/"receipt.json")
            assert r["plan"] == PARENT and r["attempt"] == f"attempts/{k}/1"
            paths.append(d/"receipt.json")
            if k == "verify":
                assert r["result"] == "failed" and "atol=0.2" in r["reason"]
                assert 'assert_allclose(jump,' in (d/"log.txt").read_text()
                paths.append(d/"log.txt")
                continue
            item = state["accepted"][k]
            assert r["result"] == "accepted" and item["path"] == r["attempt"]
            assert runner.fingerprint(task,d/"out") == item["hashes"] == r["hashes"]
            paths.extend(d/"out"/p for p in task["outputs"])
        return paths


def design():
    files = set(read(SOURCE/"plan.json")["files"])
    files.update(str(p.relative_to(ROOT)) for p in accepted_files())
    files.update(("src/shift_audit.py","src/test_shift_audit.py"))
    return dict(run_id=KEY,inputs=sorted(files),budget=dict(cpu=1),
                tasks=[dict(id="verify",script="src/shift_audit.py",args=["verify"],outputs=["result.json"],
                            needs=[],cost=dict(cpu=1),attempts=1,derived=True)],
                campaign=dict(parent=old.KEY,parent_plan=PARENT,episodes=0,training=[],schedule=old.SCHEDULE,
                    objective="Describe the recorded shift without changing its original tolerance verdict",
                    criterion="Preserve the failed 0.2 mm test. Compare the two real displacements, score and export.",
                    next="Report only the measured scenario. No simulation, replacement, or change to the primary metric."))


def movement(event,block):
    assert all(event[k] == v for k,v in old.EVENT.items())
    i = event["step"]-1
    np.testing.assert_allclose(event["before"],block[i-1,:7],atol=1.e-6,rtol=0.)
    written = np.subtract(event["requested"],event["before"])
    np.testing.assert_allclose(written,event["delta_m"]+[0.]*4,atol=1.e-7,rtol=0.)
    jump = (block[i,:3]-block[i-1,:3])*1000
    ok = bool(np.allclose(jump,[0.,30.,0.],atol=.2,rtol=0.))
    return dict(jump_mm=jump.tolist(),command_mm=(written[:3]*1000).tolist(),
                post_step_within_tolerance=ok,post_step_tolerance_mm=.2)


def assess(stage):
    import hl_score as h
    folder = output(old.KEY,stage)
    index = read(folder/"config.json")["objects"].index(old.EVENT["name"])
    with old.audit.runtime_projection():
        result = (old.movie.verify if stage == "c" else old.net.verify)(folder)
    with np.load(folder/"state.npz") as z:
        arm,obj = z["arm"][:,0],z["objects"][:,0]
        if stage == "r12":
            assert max(result["replay_max_abs"].values()) < 1.e-6
            result["projection"] = old.audit.compare(z["request"][:,0],z["commands"][:,0])
    block = obj[:,index]
    diag = movement(read(folder/"shift.json"),block)
    tcp,center = h._tcp(arm[:,7:]),h._center(block)
    gap = np.linalg.norm(tcp-center,axis=1)
    held = ((center[:,2]-center[19,2]>=.020) & (gap<.040) & (arm[:,13]<3.2))
    first = np.flatnonzero(np.convolve(held[20:135],np.ones(15,int),"valid")==15)
    control = output(old.net.LEFT if stage == "c" else old.net.KEY,"evaluate")
    with np.load(control/"state.npz") as original:
        hand = h._tcp(original["arm"][:,0,7:])
        same = obj[19,:,:3]-original["objects"][19,0,:,:3]
    diag.update(first_red_pick=int(first[0])+21 if len(first) else None,
        original_layout_gap_mm=float(np.linalg.norm(same,axis=1).max()*1000),
        reach_before_mm=float(np.linalg.norm(tcp[24]-tcp[19])*1000),
        tcp_change_at_80_mm=((tcp[79]-hand[79])*1000).tolist())
    result["disturbance"] = diag
    return result


def audit():
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromName("test_shift_audit")
    assert unittest.TextTestRunner().run(suite).wasSuccessful()
    reports = {j["variant"]:assess(k) for k,j in old.JOBS.items()}
    a,b = [reports[v]["disturbance"] for v in ("C","R12")]
    np.testing.assert_array_equal(a["jump_mm"],b["jump_mm"])
    assert not a["post_step_within_tolerance"] and not b["post_step_within_tolerance"]
    return reports


def export(approval):
    sealed(KEY,approval)
    members = [(p,p.relative_to(SOURCE).as_posix()) for p in accepted_files() if p.name != "hl_sim.log"]
    for n in (*PROOFS,"attempts/verify/1/receipt.json","attempts/verify/1/out/result.json"):
        members.append((REPAIR/n,"audit/"+n))
    dest = ROOT/f"uploads/{KEY}_{approval}.zip"
    if not dest.exists():
        part = dest.with_suffix(".zip.part")
        with ZipFile(part,"x",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p,name in members:
                z.write(p,name)
        part.rename(dest)
    with ZipFile(dest) as z:
        assert z.testzip() is None and z.namelist() == [m[1] for m in members]
    print(sha(dest),dest.relative_to(ROOT))


def main():
    assert __debug__ and Path.cwd() == ROOT
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    action = sys.argv[1]
    if action == "verify":
        assert os.environ["HJ_RUN_ID"] == KEY and os.environ["HJ_TASK_ID"] == action
        stamp = os.environ["HJ_PLAN_SHA256"]
        out = Path(os.environ["HJ_TASK_DIR"])
        assert out == output(KEY,action) and sha(REPAIR/"plan.json") == stamp
        save(out/"result.json",dict(result=audit(),stage=action,plan=stamp))
        return
    assert sys.argv[2] == KEY
    if action == "freeze":
        print(json.dumps(dict(plan_sha256=runner.freeze(design(),REPAIR),cpu_only=True)))
    elif action == "run":
        assert runner.run(REPAIR,sys.argv[3])["status"] == "done"
    else:
        assert action == "export"
        export(sys.argv[3])


if __name__ == "__main__":
    main()
