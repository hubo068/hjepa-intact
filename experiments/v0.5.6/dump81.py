"""Export only authenticated numerical evidence, never models, images or raw trajectories."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import re,json,sys,uuid
from protocol72 import ROOT
from science_checks import load,digest,accept,require
import science_runner as runner

REGISTRY={
    "v056_anchor81":(),
    "v056_confirm82":(),
    "v056_motion84":(),
    "v056_control85":(),
    "v056_transfer83":("summary83.json",),
    "v06_hjepa86":("summary86.json","dev.json","retrospective.json"),
}


def paths(root,run):
    d=root/"runs/research"/run
    result=[d/name for name in ("plan.json","state.json","events.json")]
    state=load(d/"state.json")
    assert set(state["accepted"])=={"unit","pilot","fit","evaluate","verify"}
    for stage,node in state["accepted"].items():
        path=d/node["path"]/"out/result.json"
        assert digest(path)==node["hashes"]["result.json"]
        assert load(path)["stage"]==stage and load(path)["plan"]==state["plan_sha256"]
        result.append(path)
    result.extend(root/"runs"/run/f for f in REGISTRY[run])
    if REGISTRY[run]:
        p=root/"runs"/run/REGISTRY[run][0]
        assert all(load(d/state["accepted"][k]["path"]/"out/result.json")["result"]["sha256"]==digest(p)
                   for k in ("fit","evaluate","verify"))
    return result

def export(key):
    assert __debug__ and Path.cwd().resolve()==ROOT
    run=key
    assert run in REGISTRY
    d=ROOT/"runs/research"/run
    with runner.lock(d/"run.lock"),runner.lock(d/"worker.lock"):
        v=digest(d/"plan.json")
        plan,state=runner.load(d,v)
        assert state["status"]=="done" and runner.unchanged(d,plan,state,v,accept)
        files=paths(ROOT,key)
        hashes={f.relative_to(ROOT).as_posix():digest(runner.check_path(ROOT,f)) for f in files}
        assert len(hashes)==len(files)
        dest=runner.check_path(ROOT,f"uploads/{run}_{v}.zip")
        if not dest.exists():
            part=dest.with_suffix("."+uuid.uuid4().hex+".part")
            with ZipFile(part,"x",compression=ZIP_DEFLATED) as z:
                for k in hashes:z.write(ROOT/k,k)
                z.writestr("manifest.json",json.dumps(hashes,sort_keys=True))
            part.replace(dest)
        with ZipFile(dest) as z:
            assert json.loads(z.read("manifest.json"))==hashes
        print(digest(dest),dest.relative_to(ROOT).as_posix())


def unpack(key,src,expected):
    from hashlib import sha256
    root=Path.cwd().resolve()
    assert __debug__ and key in REGISTRY
    path=runner.check_path(root,src)
    assert digest(path)==expected and path.parent==root/"results/research81"
    base=path.parent
    with ZipFile(path) as z:
        hashes=json.loads(z.read("manifest.json"))
        assert sorted(z.namelist())==sorted(list(hashes)+["manifest.json"])
        for name,h in hashes.items():
            assert re.fullmatch(r"(?:runs|logs)/[a-zA-Z0-9_./]+\.json",name)
            p=runner.check_path(base,name)
            data=z.read(name)
            assert sha256(data).hexdigest()==h
            if not p.exists():
                p.parent.mkdir(exist_ok=True,parents=True)
                with p.open("xb") as stream:stream.write(data)
            assert digest(p)==h
    assert set(hashes)=={p.relative_to(base).as_posix() for p in paths(base,key)}
    d=base/"runs/research"/(key)
    state=load(d/"state.json")
    assert digest(d/"plan.json")==state["plan_sha256"] and digest(d/"events.json")==state["events_sha256"]
    assert state["status"]=="done" and set(state["accepted"])=={t["id"] for t in load(d/"plan.json")["plan"]["tasks"]}
    print(key,len(hashes),"verified",state["plan_sha256"])


if __name__=="__main__":
    if sys.argv[1]=="export":export(sys.argv[2])
    else:
        assert sys.argv[1]=="unpack"
        unpack(*sys.argv[2:])
