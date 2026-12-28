"""Seal inputs in place, package small offline review files only."""
import tarfile,json
from pathlib import Path
from study51 import digest
root=Path('runs/v053_report')
def main():
    plan=json.loads(Path('logs/v053_plan.json').read_text())
    manifest={}
    for pattern in ['logs/v053*.json','logs/v053_*.log','logs/v053*.exit','cache/v053/metadata.json',
                    'runs/v053_fit/*.json','runs/v053_verifier/*','runs/v053_report/*']:
        for p in Path('.').glob(pattern):
            if p.is_file() and p.name!='files.json' and not p.name.endswith('.log'):manifest[str(p)]=digest(p)
    evidence=dict(manifest)
    for j in plan['jobs']:
        assert Path('logs',j['name']+'.exit').read_text().strip()=='0'
        for p in (Path('runs')/j['name']).iterdir():
            if p.is_file():evidence[str(p)]=digest(p)
    for pattern in ['src/*54.py','src/*54.sh','weights/v053/*','cache/v053/*.npz','artifacts/v01/split.json','artifacts/v01/norm.json']:
        for p in Path('.').glob(pattern):
            if p.is_file():evidence[str(p)]=digest(p)
    sha=Path('logs/v053_evidence.sha256')
    with sha.open('w') as f:
        for k,v in sorted(evidence.items()):print(v,k,sep='  ',file=f)
    manifest[str(sha)]=digest(sha)
    m=root/'files.json'
    m.write_text(json.dumps(manifest,indent=1))
    dest=Path('uploads/v053_review.tar.gz')
    with tarfile.open(dest,'w:gz') as f:
        for k in sorted(manifest):f.add(k,recursive=False)
        f.add(m,recursive=False)
    print('BUNDLE',len(evidence),len(manifest),dest.stat().st_size,digest(dest))
if __name__=='__main__':main()
