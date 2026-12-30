"""Destructive mutations here are confined to new, byte-copied fixtures."""
from pathlib import Path
import json
import shutil

from science_checks import BASELINE, digest, load, require
import science_runner as runner


def copy_verified(original, destination, sha):
    """Restore to a new path only. Two reads at most, never replace the input."""
    require(not destination.exists(), "retain the bad artifact")
    for n in (1,2):
        tmp=destination.with_name(destination.name+f".{n}.part")
        require(not tmp.exists(), "previous transfer exists")
        try:
            shutil.copyfile(original, tmp)
            if digest(tmp)==sha:
                tmp.replace(destination)
                require(digest(destination)==sha, "readback mismatch")
                return
        except OSError:
            if n==2:
                raise
    raise ValueError("untrusted transfer source")


def inject(root, baseline, out, result, report, validate, invoke):
    from replay055 import inputs, replay
    out.mkdir()
    records={}
    def rejected(name, checker):
        try:
            checker()
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            records[name]={"blocked":True,"diagnosis":str(exc)[:500]}
            return
        raise ValueError("accepted corrupted case "+name)

    # The frozen shard catalogue is the source of authority, not the broken copy.
    cfg=load(baseline/"main.json")["experiment"]
    for name in ("missing","duplicate","transfer","summary"):
        d=out/name
        shutil.copytree(baseline,d)
        c=load(d/"main.json")
        c["experiment"]["input"]=str((baseline/cfg["input"]).resolve())
        runner.save(d/"main.json",c)
        sums=load(d/cfg["shards"])["shards"]
        key=next(iter(sums))
        raw=d/key
        target=d/cfg["results"]
        if name=="missing":
            raw.rename(d/"missing.backup")
        elif name=="duplicate":
            with target.open("a",encoding="utf8") as f:
                f.write(target.read_text(encoding="utf8").splitlines()[0]+"\n")
        elif name=="transfer":
            raw.write_bytes(raw.read_bytes()[:61])
        else:
            target.write_text("{",encoding="utf8")
        before=invoke("research",d/"main.json",fail=True)
        records[name]={"blocked":True,"diagnosis":before["errors"][:2]}
        if name in ("missing","transfer"):
            if raw.exists():
                raw.rename(d/"corrupt.part")
            copy_verified(baseline/key,raw,sums[key])
            check=d/"main.json"
            records[name]["repair"]="restore one shard by frozen SHA256"
        else:
            # The personal tool rechecks every original shard and refuses good summaries.
            invoke("rebuild",d/"main.json",d/cfg["shards"],d/"rebuilt")
            check=d/"rebuilt/check.json"
            records[name]["repair"]="rebuild derived stream, preserve damaged input"
        fresh=invoke("research",check)
        require(fresh["evidence"]["experiment"]["valid"]==960,"bad recovered count")
        records[name]["rechecked"]=960

    mirror=out/"mirror"
    for p in inputs(root):
        if p.is_file():
            dest=mirror/p.relative_to(root)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dest)
    path=mirror/"results/logs/v055g_screen.json"
    plan=load(path)
    plan["jobs"][0]["weights"]="0"*64
    runner.save(path,plan)
    rejected("weight",lambda: replay(mirror, out/"wrong_weight"))
    path.rename(path.with_suffix(".wrong"))
    copy_verified(root/"results/logs/v055g_screen.json",path,BASELINE)
    stats=mirror/"results/runs/v055g_report/stats.json"
    stats.write_bytes(b"truncated")
    rebuilt=replay(mirror,out/"rebuilt_stats")
    require(rebuilt["repairs"] and rebuilt["tests"]==result["tests"],"statistics not recovered")
    records["weight"].update(rechecked=960,repair="restore authorized manifest, never substitute a model")
    records["statistics"]=dict(blocked=True,rechecked=960,repair=rebuilt["repairs"])

    bad=out/"wrong_report.md"
    require("106/160" in report, "missing numerical claim")
    bad.write_text(report.replace("106/160","107/160",1),encoding="utf8")
    rejected("claim",lambda:validate(bad))
    fixed=out/"fixed_report.md"
    fixed.write_text(report,encoding="utf8")
    validate(fixed)
    records["claim"].update(rechecked=True,repair="regenerate from accepted statistics")
    from science_delivery import historical_report
    source=Path("reports/v0.5.5/V055_dynamics.md")
    doc=mirror/source
    doc.parent.mkdir(parents=True)
    saved=(root/source).read_text(encoding="utf8")
    doc.write_text(saved.replace("106/160","107/160",1),encoding="utf8")
    rejected("published_claim",lambda:historical_report(mirror,result))
    doc.rename(doc.with_suffix(".erratum"))
    copy_verified(root/source,doc,digest(root/source))
    historical_report(mirror,result)
    records["published_claim"].update(rechecked=True,repair="verify frozen publication and quantitative rows")
    cases=load(baseline/"rows.json")
    failed=[v for v in cases if not v["bridge"]]
    empty=[v for v in failed if any(p["empty"] for p in v["pieces"].values())]
    require(empty and len(failed)==result["checks"]["policy_failures"]["main"],"policy loss removed")
    records["policy_loss"]=dict(blocked=False,failed=len(failed),empty_episodes=len(empty),
                                example=[empty[0][k] for k in ("group","seed","training")],rerun=0)
    drill=out/"process"
    runner.drill(drill)
    state=runner.status(drill)
    invoke("ops",drill/"ops.json")
    require(state["status"]=="done","live process drill")
    records["process"]=dict(blocked=True,rechecked=True,attempts=[a["task"] for a in state["attempts"]],
                            evidence="process/drill.json")
    runner.save(out/"cases.json",records)
    return records
