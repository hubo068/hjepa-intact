"""Seal raw evidence on A10, export only compact diagnostic files."""
from pathlib import Path
from collections import Counter
import hashlib,json,tarfile
from audit53 import load,csv_table
from study51 import digest
out=Path('runs/v052p_report')
def verify_episodes():
    cfg=load('logs/v052p_plan.json')
    pri=load('logs/v052p_start.json')
    assert all(digest(Path('src')/k)==sha for k,sha in pri['source'].items())
    assert len(cfg['jobs'])==60
    assert load('cache/v052p/metadata.json')['plan_sha256']==digest('logs/v052p_plan.json')
    keys=[]
    for k,value in load('cache/v052p/metadata.json')['code'].items():
        assert digest(Path('src')/(k+'.py'))==value, k
    for job in cfg['jobs']+load('logs/v052p_ref_start.json')['jobs']:
        root=Path('runs')/job['name']
        assert Path('logs',job['name']+'.exit').read_text().strip()=='0'
        for f in ('initial.json','config.json','results.json','measured.npy','centers.npy','brick_xyz.npy','trace.jsonl'):
            assert (root/f).is_file()
            keys.append(root/f)
        keys.extend(root.glob('*.jpg'))
    for glob in ('weights/v052p/*','weights/v052_fit/T3_601.pt','cache/v052p/*','src/*53.py','src/*53.sh',
                 'runs/v052p_fit/*.json','logs/v052p*.json','runs/v052p_report/*'):
        keys.extend(p for p in Path('.').glob(glob) if p.name not in ('files.json','curves') and p.is_file())
    m=Path('logs/v052p_evidence.sha256')
    with m.open('w') as f:
        for p in sorted(set(keys)):
            print(digest(p),p,sep='  ',file=f)
    print('SEALED',len(set(keys)),m)
def training():
    d=load('runs/v052p_fit/summary.json')
    rows=[]
    for k,item in d['metrics'].items():
        val=item['validation']
        rows.append(dict(group=item['group'],seed=item['seed'],tcp=val['all']['tcp_mm'],
                         orient_deg=val['all']['rot_deg'],align=val['align']['tcp_mm'],jaw=val['all']['jaw'],
                         hold=val['hold']['tcp_mm'],premature=val['preclose_fraction'],
                         reopen=val['reopen_fraction'],delta=item['max_actor_delta'],sha256=item['sha256']))
    csv_table(out/'training.csv',rows)
    qc=load('cache/v052p/metadata.json')
    csv_table(out/'quality.csv',[dict(**r,reject=' '.join(r['reasons'])) for r in qc['checks']])
def export():
    keys=[]
    for glob in ('runs/v052p_report/*','runs/v052p_fit/summary.json','logs/v052p*.json','logs/v052p_evidence.sha256',
                 'logs/v052p_fit.log','logs/v052p_run.log','cache/v052p/metadata.json'):
        keys.extend(p for p in Path('.').glob(glob) if p.name not in ('files.json','curves') and p.is_file())
    manifest={str(p):digest(p) for p in sorted(set(keys))}
    (out/'files.json').write_text(json.dumps(manifest,indent=1))
    dest=Path('uploads/v052p_review.tar.gz')
    with tarfile.open(dest,'w:gz') as f:
        for key in manifest:f.add(key,recursive=False)
        f.add(out/'files.json',recursive=False)
    print('BUNDLE',len(manifest),dest.stat().st_size,digest(dest))
if __name__=='__main__':
    training()
    verify_episodes()
    export()
