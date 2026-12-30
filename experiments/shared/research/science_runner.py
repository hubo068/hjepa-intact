"""Run an approved local or A10 experiment DAG, one foreground Python job at a time.

Checkout: python -B -m experiments science_runner.py freeze PLAN.json tmp/RUN
A10:      python -B src/science_runner.py run runs/RUN --approve SHA256
          python -B src/science_runner.py status runs/RUN
          python -B src/science_runner.py drill runs/NEW_SCRATCH_DIRECTORY

Plan: run_id, inputs (project paths), budget (resource -> integer), tasks in
topological order, optional research contract. A task has id, needs, script,
args, outputs, cost, attempts (1 or 2) and optional derived flag. Each trusted
entry validates its own work synchronously and writes into HJ_TASK_DIR. HJ_NEEDS
maps parents to verified output directories. The budget charges reservations,
including interrupted attempts. Explicitly declare imported code and inputs.
This coordinates trusted jobs. It is neither a Python sandbox nor a GPU meter.
"""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import socket
import subprocess
import sys
import time
import traceback
import uuid

SELF = Path(__file__).resolve()
FLAT = SELF.parent.name == "src"
ROOT = SELF.parents[1 if FLAT else 3]
ENTRY = "src" if FLAT else "experiments"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,94}")


class Busy(RuntimeError):
    """An attached coordinator or detached worker still owns the lease."""


def need(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


def check_path(base, p):
    p = Path(p)
    if not p.is_absolute():
        p = base / p
    # Reject redirections even if they point to some other directory inside ROOT.
    need(p.is_relative_to(base) and ".." not in p.parts and p.resolve() == p,
         f"outside allowed tree or redirected: {p}")
    return p


def work(p):
    p = check_path(ROOT, p)
    rel = p.relative_to(ROOT)
    need(len(rel.parts) >= 2 and rel.parts[0] in ("tmp", "runs"), "use tmp/NAME or runs/NAME")
    return p


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".part")
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def lock(p):
    # OS releases these locks on abrupt exits. Never break a lock based on age.
    with p.open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Busy(f"busy: {p.name}") from exc
        yield


def locked(p):
    try:
        with lock(p):
            return False
    except Busy:
        return True


def alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == "nt":
        # os.kill on Windows can terminate a process even for signal zero.
        import ctypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x100000, False, pid)
        if not h:
            return ctypes.get_last_error() == 5
        try:
            return k.WaitForSingleObject(ctypes.c_void_p(h), 0) == 258
        finally:
            k.CloseHandle(ctypes.c_void_p(h))
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def validate(plan):
    need(ID.fullmatch(plan["run_id"]), "invalid run_id")
    limits = plan["budget"]
    need(limits and all(ID.fullmatch(k) and type(v) is int and v >= 0
                        for k, v in limits.items()), "invalid budget")
    need(isinstance(plan["inputs"], list), "inputs must be a list")
    paths = set(plan["inputs"])
    remaining = limits.copy()
    seen = set()
    for task in plan["tasks"]:
        key = task["id"]
        need(ID.fullmatch(key) and key.lower() not in {x.lower() for x in seen}, "duplicate/invalid id")
        deps = task["needs"]
        need(isinstance(deps, list) and set(deps) <= seen and len(deps) == len(set(deps)),
             f"{key}: missing, cyclic or unordered dependency")
        seen.add(key)
        need(type(task.get("attempts", 1)) is int and task.get("attempts", 1) in (1, 2)
             and type(task.get("derived", False)) is bool, "bad retry policy")
        need(task["cost"] and set(task["cost"]) <= limits.keys(), "cost outside budget")
        for k, n in task["cost"].items():
            need(type(n) is int and 0 < n <= remaining[k], f"invalid minimum cost for {key}")
            remaining[k] -= n
        script = check_path(ROOT / ENTRY, ROOT / task["script"])
        need(script.suffix == ".py" and script.is_file(), "trusted Python entry required")
        paths.add(task["script"])
        args = task["args"]
        need(isinstance(args, list) and all(isinstance(a, str) and "\0" not in a for a in args),
             "args must be a list of strings")
        out = task["outputs"]
        need(isinstance(out, list) and out and len(out) == len(set(out)), "missing or duplicated outputs")
        for name in out:
            need(name and not Path(name).anchor and ".." not in Path(name).parts, "invalid output path")
    need(seen, "empty plan")
    paths.add(SELF.relative_to(ROOT).as_posix())
    paths.add(SELF.with_name("science_checks.py").relative_to(ROOT).as_posix())
    return {n: digest(check_path(ROOT, n)) for n in sorted(paths)}


def freeze(plan, directory):
    from science_checks import preflight
    d = work(directory)
    files = validate(plan)
    checks = preflight(plan, ROOT)
    d.mkdir(parents=True, exist_ok=False)
    save(d/"plan.json", dict(plan=plan, files=files, checks=checks,
                              python=sys.version, project=str(ROOT), machine=socket.gethostname()))
    sha = digest(d/"plan.json")
    save(d/"state.json", dict(plan_sha256=sha, run_id=plan["run_id"], status="frozen",
         remaining=plan["budget"], attempts=[], active=None, history=[], accepted={}, owner=None))
    return sha


def load(d, approve):
    sha = digest(d/"plan.json")
    state = read(d/"state.json")
    need(approve == sha == state["plan_sha256"], "approval or frozen manifest mismatch")
    frozen = read(d/"plan.json")
    need((frozen["project"], frozen["machine"], frozen["python"]) ==
         (str(ROOT), socket.gethostname(), sys.version), "runtime changed")
    plan = frozen["plan"]
    need(plan["run_id"] == state["run_id"], "wrong run identity")
    need(validate(plan) == frozen["files"], "version or input drift")
    remaining = plan["budget"].copy()
    tasks = {t["id"]: t for t in plan["tasks"]}
    counts = dict.fromkeys(tasks, 0)
    for a in state["attempts"]:
        key = a["task"]
        counts[key] += 1
        need(counts[key] <= tasks[key].get("attempts", 1) and
             a["path"] == f"attempts/{key}/{counts[key]}", "invalid attempt ledger")
        for k, n in tasks[key]["cost"].items():
            remaining[k] -= n
    need(remaining == state["remaining"] and min(remaining.values()) >= 0
         and all(type(n) is int for n in state["remaining"].values()), "ledger mismatch")
    return plan, state


def status(directory):
    d = work(directory)
    s = read(d/"state.json")
    active = s["active"]
    owner = s["owner"]
    worker = None
    if active is not None:
        p = check_path(d, active)/"started.json"
        if p.exists():
            worker = read(p)["pid"]
    flags = dict(coordinator_lock=locked(d/"run.lock"), worker_lock=locked(d/"worker.lock"),
                 coordinator_alive=alive(owner), worker_alive=alive(worker), worker_pid=worker)
    s["live"] = flags
    if s["status"] == "running" and not flags["coordinator_lock"]:
        s["status"] = "detached" if flags["worker_lock"] else "interrupted"
    return s


def fingerprint(task, output):
    result = {}
    for name in task["outputs"]:
        path = check_path(output, name)
        need(path.is_file() and path.stat().st_size > 0, f"absent or empty output: {name}")
        result[name] = digest(path)
    return result


def unchanged(d, plan, state, approve, accept):
    """Validate a sealed run without changing a byte of its exported evidence.

    Return False only when the normal reconciliation path needs to inspect a
    lost receipt or a damaged output. A conflicting ledger or verdict blocks.
    """
    latest = {a["task"]: a for a in state["attempts"]}
    need(state["owner"] is None and state["active"] is None and
         {t["id"] for t in plan["tasks"]} == set(latest) == set(state["accepted"]),
         "incomplete final ledger")
    need(digest(check_path(d, "events.json")) == state["events_sha256"], "progress evidence drift")
    paths = {}
    for task in plan["tasks"]:
        key = task["id"]
        a = latest[key]
        p = check_path(d, a["path"])
        need(a["result"] == "accepted" and a.get("exit", 0) == 0 and
             a["parents"] == {k: state["accepted"][k]["hashes"] for k in task["needs"]} and
             state["accepted"][key] == {"path": a["path"], "hashes": a["hashes"]},
             "inconsistent final acceptance")
        proof = check_path(p, "recovered.json" if a.get("receipt_recovered") else "receipt.json")
        if not proof.is_file():
            return False
        receipt = read(proof)
        need(receipt == dict(attempt=a["path"], plan=approve, hashes=a["hashes"],
                             result="accepted", finished=a["finished"]), "receipt disagreement")
        paths[key] = p/"out"
        try:
            if fingerprint(task, paths[key]) != a["hashes"]:
                return False
        except (OSError, ValueError):
            return False
    need(accept(plan, ROOT, paths) == state["science"], "scientific verdict drift")
    need(load(d, approve)[1] == state, "state changed during revalidation")
    return True


def worker(d, approve, attempt):
    # Independent lease covers the window after losing the supervisor.
    with lock(d/"worker.lock"):
        plan, s = load(d, approve)
        need(attempt == s["active"] == s["attempts"][-1]["path"], "stale worker")
        rec = s["attempts"][-1]
        t = next(t for t in plan["tasks"] if t["id"] == rec["task"])
        p = check_path(d, attempt)
        need(not (p/"started.json").exists(), "already started")
        save(p/"started.json", dict(at=now(), pid=os.getpid(), plan=approve))
        out = p/"out"
        out.mkdir()
        paths = {k: str(d/s["accepted"][k]["path"]/"out") for k in t["needs"]}
        os.environ.update(HJ_TASK_DIR=str(out), HJ_NEEDS=json.dumps(paths),
                          HJ_TASK_ID=t["id"], HJ_RUN_ID=plan["run_id"], HJ_PLAN_SHA256=approve)
        info = dict(attempt=attempt, plan=approve, result="failed")
        try:
            script = ROOT/t["script"]
            if script == SELF:
                fixture(t["args"], p)
            else:
                sys.path.insert(0, str(script.parent))
                sys.argv = [str(script), *t["args"]]
                try:
                    runpy.run_path(str(script), run_name="__main__")
                except SystemExit as exc:
                    if exc.code not in (None, 0):
                        raise
            # A step whose inputs changed while it ran cannot mint a receipt
            # that would become reusable when those files are later restored.
            load(d, approve)
            info.update(result="accepted", hashes=fingerprint(t, out))
        except BaseException as exc:
            traceback.print_exc()
            info.update(reason=type(exc).__name__ + ": " + str(exc))
            if isinstance(exc, SystemExit) and exc.code == 75:
                info["result"] = "transient"
        info["finished"] = now()
        save(p/"receipt.json", info)
        return 0 if info["result"] == "accepted" else 1


def run(directory, approve):
    from science_checks import preflight, accept

    d = work(directory)
    with lock(d/"run.lock"):
        with lock(d/"worker.lock"):
            plan, s = load(d, approve)
            preflight(plan, ROOT)
            if s["status"] == "done" and unchanged(d, plan, s, approve, accept):
                return s
            if s["active"] is not None:
                # A prior coordinator exited. Only the matching token may be reclaimed.
                s["history"].append(dict(at=now(), event="reconcile", path=s["active"]))
                s["active"] = None
            # Rebuild the acceptance frontier in dependency order every pass.
            # A blocked upstream must never leave stale children or a stale
            # scientific verdict in the set of currently usable artifacts.
            s.update(owner=os.getpid(), status="running", accepted={})
            s.pop("science", None)
            save(d/"state.json", s)

        def commit():
            save(d/"state.json", s)

        def note(event, **fields):
            s["history"].append(dict(at=now(), event=event, **fields))
            commit()

        def receipt(task, a):
            p = check_path(d, a["path"])
            missing = not (p/"receipt.json").is_file()
            if missing:
                # A lost worker receipt does not undo a durable supervisor
                # acknowledgement. Recover only after checking each old hash.
                if "hashes" not in a:
                    if a.get("result") == "failed":
                        return dict(result="failed", reason="missing failed receipt")
                    return dict(result="interrupted", reason="worker exited without receipt")
                row = {k: a[k] for k in ("attempt", "plan", "finished", "hashes")}
                row["result"] = "accepted"
            else:
                row = read(p/"receipt.json")
            need(row["plan"] == approve and row["attempt"] == a["path"], "wrong receipt version")
            if "hashes" in a:
                need(row["result"] == "accepted", "conflicting receipt after acceptance")
            if row["result"] == "accepted":
                need(a.get("exit", 0) == 0, "abnormal exit after receipt")
                try:
                    actual = fingerprint(task, p/"out")
                    need(row["hashes"] == actual, "artifact digest changed")
                    if "hashes" in a:
                        need(actual == a["hashes"], "previously accepted result changed")
                except (ValueError, OSError) as exc:
                    return dict(result="damaged", reason=str(exc))
                if missing and (not a.get("receipt_recovered") or not (p/"recovered.json").exists()):
                    save(p/"recovered.json", row)
                    a["receipt_recovered"] = True
                    note("receipt_recovered", task=a["task"], path=a["path"])
            return row

        def ensure(task):
            key = task["id"]
            parents = {k: s["accepted"][k]["hashes"] for k in task["needs"]}
            history = [a for a in s["attempts"] if a["task"] == key]
            while True:
                if history:
                    a = history[-1]
                    row = receipt(task, a)
                    if row["result"] == "accepted" and parents != a["parents"]:
                        row = dict(result="stale", reason="upstream inputs changed")
                    a.update(row)
                    if row["result"] == "accepted":
                        s["accepted"][key] = dict(path=a["path"], hashes=row["hashes"])
                        commit()
                        return
                    s["accepted"].pop(key, None)
                    note(row["result"], task=key, path=a["path"], reason=row.get("reason"))
                    recoverable = row["result"] in ("interrupted", "transient")
                    recoverable |= task.get("derived", False) and row["result"] in ("damaged", "stale")
                    need(recoverable, f"{key}: investigate {row['result']}")
                need(len(history) < task.get("attempts", 1), f"{key}: attempt limit")
                need(all(s["remaining"][k] >= n for k, n in task["cost"].items()), f"{key}: budget")
                name = f"attempts/{key}/{len(history)+1}"
                p = check_path(d, name)
                need(not p.exists(), "attempt directory already exists")
                a = dict(task=key, path=name, reserved=now(), parents=parents)
                history.append(a)
                s["attempts"].append(a)
                for k, n in task["cost"].items():
                    s["remaining"][k] -= n
                s["active"] = name
                commit()
                p.mkdir(parents=True)
                command = [sys.executable, "-B", str(SELF), "_worker", str(d), "--approve", approve,
                           "--attempt", name]
                with (p/"log.txt").open("xb") as f:
                    child = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT,
                                             cwd=ROOT, stdin=subprocess.DEVNULL)
                    a["pid"] = child.pid
                    commit()
                    a["exit"] = child.wait()
                s["active"] = None
                commit()
                if a["exit"] and (p/"receipt.json").exists():
                    need(read(p/"receipt.json")["result"] != "accepted", "abnormal exit after receipt")

        try:
            checked = {}
            failed = {}
            events = []
            def progress(done=False):
                stamp = now()
                while events and events[-1]["at"] == stamp:
                    stamp = now()
                events.append(dict(at=stamp, version=approve, run_id=plan["run_id"],
                                   state="done" if done else "running", completed=len(checked)))
                save(d/"events.json", events)
            progress()
            for task in plan["tasks"]:
                key = task["id"]
                try:
                    need(set(task["needs"]) <= checked.keys(), f"{key}: upstream blocked")
                    ensure(task)
                    checked[key] = d/s["accepted"][key]["path"]/"out"
                    progress()
                except ValueError as exc:
                    failed[key] = str(exc)
            need(not failed, str(failed))
            verdict = accept(plan, ROOT, checked)
            need(load(d, approve)[1] == s, "state changed during acceptance")
            for t in plan["tasks"]:
                key = t["id"]
                need(fingerprint(t, checked[key]) == s["accepted"][key]["hashes"], "output drift")
            progress(done=True)
            s.update(status="done", owner=None, science=verdict, events_sha256=digest(d/"events.json"))
            note("verified", tasks=len(checked))
            return s
        except BaseException as exc:
            s.update(status="blocked", owner=None)
            note("blocked", reason=str(exc))
            raise


def fixture(args, path):
    """CPU-only fault fixture. It cannot launch a user-supplied command."""
    need(args in (["policy"], ["wait"], ["interrupt"], ["summary"]), "unsupported fixture")
    if args == ["wait"]:
        stop = time.monotonic() + 45
        while not (path/"release").exists():
            need(time.monotonic() < stop, "drill timeout")
            time.sleep(.05)
    if args == ["interrupt"] and path.name == "1":
        os._exit(71)
    data = dict(fixture=True, grasp=False, failure="empty_grasp", score=0)
    for parent in json.loads(os.environ["HJ_NEEDS"]).values():
        need(read(Path(parent)/"decision.json") == data, "policy failure was altered")
    save(path/"out/decision.json", data)


def drill(directory):
    """Exercise real PID interruption, duplicate suppression and bounded recovery."""
    d = work(directory)
    jobs = []
    for key in ("policy", "wait", "interrupt", "summary"):
        jobs.append(dict(id=key, needs=[jobs[-1]["id"]] if jobs else [],
                         script=SELF.relative_to(ROOT).as_posix(), args=[key],
                         outputs=["decision.json"], cost={"cpu":1}, attempts=2,
                         derived=key == "summary"))
    plan = dict(run_id="isolated_drill", budget={"cpu":6}, inputs=[], tasks=jobs)
    sha = freeze(plan, d)
    cmd = [sys.executable, "-B", str(SELF), "run", str(d), "--approve", sha]
    gate = d/"attempts/wait/1"
    with (d/"coordinator.log").open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 40
            while not (gate/"started.json").exists():
                need(proc.poll() is None and time.monotonic() < deadline, "worker did not start")
                time.sleep(.05)
            live = status(d)
            need(live["live"]["worker_alive"] and live["live"]["worker_lock"], "worker not observed")
            need(subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode == 3,
                 "duplicate launch allowed")
            proc.terminate()  # Only our just-created isolated coordinator.
            proc.wait(timeout=10)
            orphan = status(d)
            need(orphan["status"] == "detached" and orphan["live"]["worker_alive"], "lost worker")
            need(subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode == 3,
                 "detached worker incorrectly restarted")
        finally:
            (gate/"release").touch()
            if proc.poll() is None:
                proc.wait(timeout=20)
    deadline = time.monotonic() + 15
    while locked(d/"worker.lock"):
        need(time.monotonic() < deadline, "orphan did not finish")
        time.sleep(.05)
    recovered = run(d, sha)
    need(len(recovered["attempts"]) == 5, "unexpected recovery count")
    # Deliberately corrupt only this drill's derived output.
    broken = d/recovered["accepted"]["summary"]["path"]/"out/decision.json"
    broken.write_text("truncated", encoding="utf-8")
    run(d, sha)
    final = run(d, sha)
    jobs = [a["task"] for a in final["attempts"]]
    need(jobs == ["policy","wait","interrupt","interrupt","summary","summary"], "unrelated rerun")
    need(final["remaining"] == {"cpu":0}, "unexpected budget")
    save(d/"ops.json", dict(progress=dict(events="events.json", run_id=plan["run_id"],
         expected_version=sha, expected_total=4, max_idle_s=120, max_age_s=14400, require_done=True)))
    result = dict(fixture=True, status="PASS", plan_sha256=sha, duplicate_blocked=True,
                  detached_blocked=True, coordinator_pid=proc.pid, worker_pid=orphan["live"]["worker_pid"],
                  policy_failure_preserved=True, attempts=jobs, remaining=final["remaining"])
    save(d/"drill.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "run", "status", "drill", "_worker"))
    parser.add_argument("path", type=Path)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--approve")
    parser.add_argument("--attempt")
    a = parser.parse_args(argv)
    try:
        if a.command == "freeze":
            need(a.directory is not None, "missing directory")
            result = dict(plan_sha256=freeze(read(check_path(ROOT, a.path)), a.directory))
        elif a.command == "run":
            result = run(a.path, a.approve)
        elif a.command == "status":
            result = status(a.path)
        elif a.command == "drill":
            result = drill(a.path)
        else:
            return worker(work(a.path), a.approve, a.attempt)
        print(json.dumps(result, allow_nan=False))
        return 0
    except Busy as exc:
        print(json.dumps(dict(status="busy", reason=str(exc))))
        return 3
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="blocked", reason=str(exc))))
        return 2


if __name__ == "__main__":
    sys.exit(main())
