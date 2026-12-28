from pathlib import Path
import hashlib,tarfile,json
from study51 import digest
from audit53 import load

OUT=Path('runs/v052far_report')
def main():
    items=[]
    for j in load('logs/v052far_start.json')['repeat']+load('logs/v052far_plan.json')['jobs']:
        root=Path('runs')/j['name']
        assert Path('logs',j['name']+'.exit').read_text().strip()=='0'
        items.extend(root/q for q in ('centers.npy','measured.npy','initial.json','results.json','trace.jsonl','config.json'))
        items.extend(root.glob('*.jpg'))
    for pat in ('logs/v052far*.json','src/*53.py','src/*53.sh','runs/v052far_report/*','weights/v052p/*_601.pt'):
        items.extend(p for p in Path('.').glob(pat) if p.is_file() and p.name!='files.json')
    with Path('logs/v052far_evidence.sha256').open('w') as f:
        for p in sorted(set(items)):print(digest(p),p,sep='  ',file=f)
    print('SEALED',len(set(items)))
    manifest={str(p):digest(p) for pattern in ('logs/v052far*.json','logs/v052far_run.log','logs/v052far_evidence.sha256','runs/v052far_report/*') for p in Path('.').glob(pattern) if p.is_file() and p.name!='files.json'}
    (OUT/'files.json').write_text(json.dumps(manifest,indent=1))
    dest=Path('uploads/v052far_review.tar.gz')
    with tarfile.open(dest,'w:gz') as f:
        for k in sorted(manifest):f.add(k,recursive=False)
        f.add(OUT/'files.json',recursive=False)
    print('BUNDLE',len(manifest),dest.stat().st_size,digest(dest))
if __name__=='__main__':main()
