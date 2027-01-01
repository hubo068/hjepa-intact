"""Verify an existing R12 recording on CPU. Preserve the failed audit in place."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import net_record_trial as old
from hl_trial import BASE, ROOT, output, read, runner, save, sealed, sha

KEY = "v057_net_verify"
PARENT = "21a4f0d78df6b31adfadb7f9ce67a49d3c89e28a4a59145215f0dd84bc7c05e1"
SOURCE = BASE/old.KEY
REPAIR = BASE/KEY
PROOFS = ("plan.json","state.json","events.json")


@contextmanager
def runtime_projection():
    """hl_record.last is a copy of armstate (float32), even after float64 warm commands."""
    import pick51
    project = pick51.project

    def reproduce(last, request):
        return project(last.astype(np.float32),request)

    with patch.object(pick51,"project",reproduce):
        yield


def compare(a,b):
    import pick51
    assert a.shape == b.shape == (590,14)

    def rebuild():
        return np.concatenate([pick51.project(b[t-1],a[t:t+5])[0] for t in range(20,590,5)])

    delta = abs(rebuild()-b[20:])
    with runtime_projection():
        correct = rebuild()
    np.testing.assert_array_equal(correct,b[20:])
    return dict(before=float(delta.max()),before_over_tolerance=int((delta>1.e-7).sum()),
                after=float(abs(correct-b[20:]).max()),scalars=int(correct.size))


def accepted_files():
    with runner.lock(SOURCE/"run.lock"), runner.lock(SOURCE/"worker.lock"):
        plan,state = runner.load(SOURCE,PARENT)
        assert state["status"] == "blocked" and state["active"] is None and state["owner"] is None
        assert set(state["accepted"]) == {"unit","pilot","fit","evaluate"}
        assert state["attempts"][-1]["result"] == "failed" and len(state["attempts"]) == 5
        paths = [SOURCE/name for name in PROOFS]
        events = read(SOURCE/"events.json")
        assert events[-1]["completed"] == 4 and events[-1]["version"] == PARENT
        assert all(e["run_id"] == old.KEY for e in events)
        for task in plan["tasks"]:
            k = task["id"]
            d = SOURCE/"attempts"/k/"1"
            r = read(d/"receipt.json")
            assert r["plan"] == PARENT and r["attempt"] == f"attempts/{k}/1"
            paths.append(d/"receipt.json")
            if k == "verify":
                assert r["result"] == "failed" and "atol=1e-07" in r["reason"]
                assert 'assert_allclose(cmd, data["command_sent"]' in (d/"log.txt").read_text()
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
    files.update(("src/net_verify.py","src/test_net_verify.py"))
    return dict(run_id=KEY,inputs=sorted(files),budget=dict(cpu=1),
                tasks=[dict(id="verify",script="src/net_verify.py",args=["verify"],outputs=["result.json"],
                            needs=[],cost=dict(cpu=1),attempts=1,derived=True)],
                campaign=dict(parent=old.KEY,parent_plan=PARENT,episodes=0,training=[],job=old.JOB,
                              objective="Repair only offline projection replay, keeping the GPU take and failure",
                              criterion="Exact projected commands, unchanged score and image checks",
                              next="Export both original and verification records. No simulation."))


def audit():
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromName("test_net_verify")
    assert unittest.TextTestRunner().run(suite).wasSuccessful()
    data = output(old.KEY,"evaluate")
    with np.load(data/"state.npz") as z:
        assert z["arm"].dtype == np.float32
        stats = compare(z["request"][:,0],z["commands"][:,0])
    with runtime_projection():
        result = old.verify(data)
    assert max(result["replay_max_abs"].values()) < 1.e-6
    result.update(projection=stats,parent_plan=PARENT)
    return result


def export(approval):
    sealed(KEY,approval)
    members = [(p,p.relative_to(SOURCE).as_posix()) for p in accepted_files() if p.name != "hl_sim.log"]
    for n in (*PROOFS,"attempts/verify/1/receipt.json","attempts/verify/1/out/result.json"):
        members.append((REPAIR/n,"repair/"+n))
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
