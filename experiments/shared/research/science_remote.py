"""Read-only export of the evidence needed for the local personal gates."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from science_checks import digest, require, load
from science_runner import status, check_path, lock


def export_trial(root, d, approved):
    from science_runner import load as frozen, unchanged
    from science_checks import accept
    with lock(d/"run.lock"), lock(d/"worker.lock"):
        plan,state=frozen(d,approved)
        require(state["status"]=="done" and unchanged(d,plan,state,approved,accept),"invalid trial")
        return archive_trial(root,d,approved,state)


def archive_trial(root,d,approved,state):
    require(state["plan_sha256"]==digest(d/"plan.json")==approved, "different plan")
    trial=load(d/"plan.json")["plan"]["research"]
    require(trial["kind"]=="trial","trial plan needed")
    files=["plan.json","events.json","state.json"]
    for step,key in (("fit","fit.json"),("verify","observations.json"),("evaluate","evaluate.json")):
        a=state["accepted"][trial["stages"][step]]
        name=a["path"]+"/out/"+key
        require(digest(check_path(d,name))==a["hashes"][key],"changed trial output")
        files.append(name)
    # No general-purpose 'fetch everything' path. In particular no camera frames,
    # checkpoints, code, secrets or raw training/validation/blind demonstration files.
    dest=check_path(root,"uploads/trial_"+d.name+"_"+approved+".zip")
    if not dest.exists():
        from uuid import uuid4
        temp=dest.with_suffix("."+uuid4().hex+".part")
        with ZipFile(temp,"x",compression=ZIP_DEFLATED) as z:
            for f in files:
                z.write(check_path(d,f),f)
        temp.replace(dest)
    with ZipFile(dest) as z:
        require(z.namelist()==files,"wrong archive")
        for name in files:
            require(z.read(name)==(d/name).read_bytes(),"stale archive")
    return dest


def release(root,run_id,approved):
    from science_delivery import finish_trial
    from science_runner import lock
    src=root/"results/research"/run_id/"trial.zip"
    require(src.resolve()==src and digest(src)==src.with_suffix(".zip.sha256").read_text().strip(),
            "deployment export not verified")
    d=root/"tmp/research_import"/run_id/digest(src)
    require(d.resolve()==d,"indirect evidence path")
    d.mkdir(exist_ok=True,parents=True)
    with lock(d/"import.lock"):
        with ZipFile(src) as z:
            import re
            require(len(set(z.namelist()))==len(z.namelist())==6, "expected exactly six evidence files")
            for name in z.namelist():
                require(name in ("plan.json","events.json","state.json") or
                        re.fullmatch(r"attempts/[A-Za-z0-9_.-]+/[12]/out/(observations|evaluate|fit)\.json",name),
                        "unapproved file type")
                target=check_path(d,name)
                if not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open("xb") as f:
                        f.write(z.read(name))
                require(target.read_bytes()==z.read(name),"local import changed")
        state=load(d/"state.json")
        require(state["run_id"]==run_id and digest(d/"plan.json")==approved,"wrong experiment")
        return finish_trial(d,state)


def install(folder):
    """Stage is checksum-verified by the SSH bridge before invoking this function."""
    from science_runner import lock,locked
    import contextlib
    import os
    import shutil
    root=Path.cwd()
    require(root==Path("/data/hubo/H-JEPA+INTACT") and (root/"src").resolve()==root/"src","project")
    staged=check_path(root/"uploads",folder.resolve())
    target=root/"src"
    files=sorted(staged.glob("*.py"))
    require(all(f.is_file() and not f.is_symlink() and f.name.removeprefix("test_").startswith(
            ("science_","isaac_evidence","replay055")) for f in files),"foreign worker")
    with lock(root/"uploads"/"science_install.lock"), contextlib.ExitStack() as leases:
        for item in (root/"runs/research").glob("*/state.json"):
            if load(item)["status"]!="done":
                raise RuntimeError("resolve unfinished workflow before replacing modules: "+str(item.parent))
            for name in ("run.lock","worker.lock"):
                leases.enter_context(lock(item.parent/name))
        old=staged/"prior"
        old.mkdir()
        for f in files:
            to=check_path(target,f.name)
            if to.exists():
                if digest(to)==digest(f):
                    continue
                shutil.copy2(to,old/f.name)
            dest=staged/(f.name+".new")
            shutil.copy2(f,dest)
            os.replace(dest,to)
        require(all(digest(f)==digest(target/f.name) for f in files),"install verification")
    print("verified research sources",len(files))


def inventory(base):
    """Discover existing run IDs after a disconnected session. Age never breaks a lock."""
    import time
    runs=[]
    for folder in sorted(base.glob("*/")):
        if not folder.is_dir():
            continue
        try:
            check_path(base,folder)
            s=status(folder)
            row=dict(directory=folder.name,plan=s["plan_sha256"],status=s["status"],live=s["live"],
                     remaining=s["remaining"],active=s["active"],accepted=len(s["accepted"]),
                     attempts=len(s["attempts"]),last=s["history"][-1:] or [])
            require(row["plan"]==digest(check_path(folder,"plan.json")), "changed frozen plan")
            if s["active"]:
                log=check_path(folder,s["active"]+"/log.txt")
                if log.exists():
                    row["log_bytes"]=log.stat().st_size
                    row["seconds_since_log"]=round(time.time()-log.stat().st_mtime,1)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            row=dict(directory=folder.name,status="inspect",reason=str(exc)[:200])
        runs.append(row)
    return runs


if __name__=="__main__":
    import sys
    if sys.argv[1:] in (["--inventory"],["--guard"]):
        root=Path.cwd()
        require(root==Path("/data/hubo/H-JEPA+INTACT"),"main project only")
        entries=inventory(check_path(root,"runs/research"))
        if sys.argv[1]=="--guard":
            require(all(r["status"]=="done" and not r["live"]["worker_lock"]
                        and not r["live"]["coordinator_lock"] for r in entries),
                    "resolve unfinished research jobs before full deployment")
        else:
            print(json.dumps(entries,allow_nan=False))
    else:
        require(len(sys.argv)==1,"unknown operation")
        install(Path(__file__).resolve().parent)
