"""Seal train, validation and test provenance; bundle only derived artifacts for review."""
from pathlib import Path
from study51 import save
from verify55 import verify,read,checksum
import json,tarfile
from concurrent.futures import ThreadPoolExecutor

ROOT=Path('runs/v53b_report')
def main():
    folders=['v53b_report','v53b_verifier','v53b_dev_report','v53b_standard','v53b_pilot_report','v53b_recovery','v53c_report']
    export=set()
    for folder in folders:
        export.update(f for f in Path('runs',folder).iterdir() if f.suffix in
                      ['.json','.csv','.mp4','.png','.html','.txt','.zip'] and f.name not in ('files.json','curves.json'))
    for f in ['v53b_start','v53b_plan','v53b_dev','v53b_pilot','v53b_preflight','v53w_plan','v53w_start','v53w_test','v53c_plan','v53c_start']:
        x=Path('logs',f+'.json')
        assert x.is_file(),x
        export.add(x)
    p=read(Path('logs/v53b_plan.json'))
    w=read(Path('logs/v53w_plan.json'))
    evidence=set(export)
    for k in ['weights/v53b','weights/v53b_standard','cache/v53b']:
        evidence.update(f for f in Path(k).rglob('*') if f.is_file())
    for pattern in ['*55.py','*55w.py','*55c.py','*55.sh','*55w.sh','*55c.sh','viewer55.html','net54.py','trial54.py',
                    'features53.py','net53.py','space53.py','worker54.py','verifier54.py','audit54.py',
                    'bench51.py','score51.py','audit53.py','intact.py','pick51.py','report54.py']:
        evidence.update(Path('src').glob(pattern))
    evidence.update(Path('weights/v053').glob('*.pt'))
    evidence.update(map(Path,['weights/v053/verifier.json','artifacts/v01/norm.json','artifacts/v01/split.json',
        'runs/v53b_verifier/archive.npz','runs/v53b_report/curves.json']))
    for name in ['v53b_fit','v53w_fit','v53b_curate','v53b_precheck','v53b_pilot_report','v53w_run','v53c_run']:
        assert Path('logs',name+'.exit').read_text().strip()=='0'
    for j in p['pilot']+p['jobs']+w['jobs']+read(Path('logs/v53c_plan.json'))['jobs']:
        assert Path('logs',j['name']+'.exit').read_text().strip()=='0'
        folder=Path('runs',j['name'])
        assert (folder/'results.json').is_file()
        evidence.update(f for f in folder.iterdir() if f.is_file())
        evidence.update(Path('logs',j['name']+ext) for ext in ['.exit','.log'])
    for pattern in ['v53b_scan*.json','v53b_lane*.error','v53w_lane*.exit']:
        evidence.update(Path('logs').glob(pattern))
    manifest=Path('logs/v53b_evidence.sha256')
    paths=sorted(evidence)
    with ThreadPoolExecutor(4) as pool,manifest.open('x') as f:
        for p,h in zip(paths,pool.map(checksum,paths)):print(h,p,sep='  ',file=f)
    export.add(manifest)
    save(ROOT/'files.json',{str(f):checksum(f) for f in sorted(export)})
    verify(Path('.'))
    export.add(ROOT/'files.json')
    bundle=Path('uploads/v53b_review.tar.gz')
    with tarfile.open(bundle,'x:gz',compresslevel=5) as tar:
        for f in sorted(export):tar.add(f,recursive=False)
    print('BUNDLE',len(paths),len(export),bundle.stat().st_size,checksum(bundle))
if __name__=='__main__':main()
