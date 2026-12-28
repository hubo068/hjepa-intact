"""Resume only missing jobs after an import failure, preserving every original log."""
from pathlib import Path
import subprocess,os,time,json
from concurrent.futures import ThreadPoolExecutor
from study51 import save,digest
from study53 import done
TAG='v052p_resume'
def load(p):return json.loads(Path(p).read_text())
def launch(g):
    time.sleep(13*g)
    name=f'{TAG}_lane{g}'
    with Path('logs',name+'.launcher').open('x') as f:
        subprocess.run(['bash','src/recover53.sh'],stdout=f,stderr=subprocess.STDOUT,check=True,
                       env=dict(os.environ,STUDY_TAG=TAG,GPU43=str(g),RUN=name))
def main():
    assert Path.cwd().resolve()==Path('/data/hubo/H-JEPA+INTACT')
    plan=load('logs/v052p_plan.json')
    refs=load('logs/v052p_ref_start.json')
    assert refs['original']==load('cache/v052p/metadata.json')['plan_sha256']==digest('logs/v052p_plan.json')
    assert load('logs/v052p_trained.json')['run_sha']==digest('runs/v052p_fit/summary.json')
    work=[]
    archived={}
    for j in plan['jobs']+refs['jobs']:
        name=j['name']
        assert name.replace('_','').isalnum()
        root=Path('runs')/name
        flag=Path('logs',name+'.exit')
        log=Path('logs',name+'.log')
        if flag.exists() and flag.read_text().strip()=='0':
            assert done(j)
            continue
        if flag.exists():
            assert j['label']=='One' and flag.read_text().strip()=='1'
            assert "No module named 'trial53'" in log.read_text()
            assert root.is_dir() and not list(root.iterdir()) and not root.is_symlink()
            # Preserve the exact original filenames inside the attempt archive.
            for p in (root,flag,log):
                dest=p.parent/'v052p_import_attempt'/p.name
                dest.parent.mkdir(exist_ok=True)
                assert not dest.exists()
                archived[str(dest)]='empty' if p.is_dir() else digest(p)
                p.rename(dest)
        assert not (root.exists() or log.exists() or flag.exists())
        work.append(j)
    assert len(work)==40 and all(j['split']=='test' for j in work)
    save(Path('logs',TAG+'_start.json'),dict(jobs=work,archive=archived,plan=refs['original']))
    print('READY',time.ctime(),len(work),flush=True)
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(launch,g) for g in range(4)]
        for _ in range(1700):
            for f in fs:
                if f.done():f.result()
            if all(done(j) for j in work if j['label'] not in ('Mean','Nearest')):
                save(Path('logs/v052p_main_done.json'),dict(time=time.ctime(),n=400))
                break
            time.sleep(3)
        for f in fs:f.result()
    assert all(done(j) for j in work)
    print('COMPLETE',time.ctime(),len(work),flush=True)
if __name__=='__main__':main()
