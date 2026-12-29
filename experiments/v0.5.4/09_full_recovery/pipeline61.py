"""Stage barrier for full episodes. Consume only complete, immutable physical runs.

Start with 'python -B src/queue61.py legacy', then start this monitor.
A stopped stage may be resumed after inspecting the batch logs.
"""
import subprocess,sys,time
from pathlib import Path
from queue61 import L,D,read,sources,release,TAG


def wait(names):
    pending=set(names)
    while pending:
        for n in list(pending):
            p=L/(n+'.exit')
            if not p.exists() or not p.read_text().strip():continue
            if p.read_text().strip()!='0':
                raise RuntimeError(f'{n} failed. Inspect its log before continuing')
            pending.remove(n)
            print(time.ctime(),'complete',n,len(pending),'left',flush=True)
        if pending:time.sleep(12)


def run(script,*args):
    print(time.ctime(),script,*args,flush=True)
    subprocess.run([sys.executable,'-B','src/'+script+'.py',*args],check=True)


def panel(split,prior=None):
    p=L/f"{TAG}_{split}.json"
    if prior is not None and not p.exists():
        release(split,read(L/f"{TAG}_after_{prior}.json"))
    return [entry['name'] for entry in read(p)['jobs']]


def main():
    wait([s for s,j in sources(('train','val','fresh'))])
    dev=panel("dev","legacy")
    wait(panel("legacy"))
    hist=D/'v054e_history'
    if not (hist/'episodes.json').exists():run("outcomes61","legacy",hist)
    if not (hist/'summary.json').exists():run("panel61","legacy",hist)
    wait(dev)
    root=D/'v054e_dev'
    weights=Path('weights/v054e')
    lock=D/'v054e_predictions.json'
    if not (root/'episodes.json').exists():run("outcomes61","dev",root)
    if not (weights/'summary.json').exists():run("fitvalue61",root/'trainval.jsonl',weights)
    if not lock.is_file():run("panel61",'freeze',weights,lock)
    fresh=panel("fresh","dev")
    wait(fresh)
    report=D/'v054e_report'
    if not (report/'episodes.json').exists():run("outcomes61","fresh",report)
    if not (report/'panel.csv').exists():run("panel61",'score',weights,lock,report)
    if (Path("src/viewer61.py")).is_file() and not (report/"paired.html").exists():
        run("viewer61",report,lock)
    print(time.ctime(),"complete",flush=True)


if __name__=='__main__':main()
