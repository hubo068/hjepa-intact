"""A held-out, unfitted 20 Hz to 30 Hz transfer check. Never report contacts as a sequence."""
import os,sys
from pathlib import Path
from protocol121 import MDEV,MPAIR,MT,ROOT,contract,config,active,bounded,run_many,artifact,load,digest,receipts,COUNT
from baseline62 import save

def design():
    import mt128live as live
    run=active()
    assert run in (MDEV,MPAIR)
    task="dev" if run==MDEV else "pair"
    out=ROOT/"weights"/MT
    paths=live.files(task,out)+["src/launch123.sh"]+receipts(MT,"fit","evaluate","verify")
    if run==MPAIR:paths+=receipts(MDEV,"verify")
    assert artifact(MT,"verify")==artifact(MT,"evaluate")
    assert artifact(MT,"fit")["0"]["manifest"]==digest(out/"fit.json")
    jobs=live.jobs(task,out)
    assert len(jobs)*10==COUNT[run]
    return contract(run,paths,dict(unit={},pilot={},fit={},evaluate=dict(episodes=COUNT[run],
        gpu_seconds=config()["allocation"][run]),verify={}),
        "Compare task sharing on Isaac replays of the learned 20 Hz policy, unprivileged observations only",
        criterion="Ten roots per task, record every episode, native term, task proxy, tracking, safety. No retries, no order claims, no selection.",
        hypothesis="Common skills may transfer from recorded demonstrations across an uncalibrated domain boundary.",
        jobs=jobs,tasks=list(live.TASKS),groups=["MT3"] if run==MDEV else list(live.m.KINDS),
        training=[live.SEED],device_schedule=dict(visible=[0,1,2],withheld=[3]),shots=48)

def execute(stage,plan):
    run=active()
    jobs=plan["campaign"]["jobs"]
    d=ROOT/"runs"/run
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_mt128live"]],False)
        return dict(tests=True)
    if stage=="pilot":
        from mt128live import roots
        for i in range(3):
            assert len(set(roots("dev",i)+roots("pair",i)))==20
        return dict(batches=len(jobs),causal=True)
    if stage=="fit":
        return dict(updates=0,weights={j["run"]:j["weights"] for j in jobs})
    if stage=="evaluate":
        d.mkdir()
        save(d/"schedule.json",jobs)
        bounded([["bash","src/launch123.sh",str(i),run] for i in range(3)])
        assert all((ROOT/"logs"/(j["run"]+".exit")).read_text().strip()=="0" for j in jobs)
        return dict(episodes=len(jobs)*10,schedule=digest(d/"schedule.json"))
    assert stage=="verify" and load(d/"schedule.json")==jobs
    import mt128audit
    return mt128audit.verify(jobs)
