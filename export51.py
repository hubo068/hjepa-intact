"""Gather a compact review packet. Only project code hashes, scores and summaries."""
from pathlib import Path
import hashlib,tarfile,json
ROOT=Path('runs/v051_report')
def build():
    for f in ['picks.json','effects.json','bounded.json','training.csv','comparison.mp4','comparison.png']:
        assert (ROOT/f).is_file(),f
    inputs=[]
    for glob in ('runs/v051_report/*','runs/v051_check/check.json','runs/v052_fit/*.json','runs/v051_shadow/result.json',
           'runs/v052_shadow/result.json','logs/v051_probe_plan.json','logs/v051_probe_start.json','logs/v051_preflight.log',
           'logs/v051_resume_plan.json','logs/v051_bound_plan.json','cache/v052_sim/metadata.json','logs/v051_v052_evidence.sha256',
           'logs/v051_probe_trained.json','logs/v052_fit.log','logs/v051_sequence.log','logs/v051_sequence2.log'):
        inputs.extend(Path('.').glob(glob))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs if p.is_file() and p.name!='files.json'}
    (ROOT/'files.json').write_text(json.dumps(hashes,indent=1))
    dest=Path('uploads/v051_review.tar.gz')
    with tarfile.open(dest,'w:gz') as fs:
        for p in sorted(hashes):fs.add(p,recursive=False)
        fs.add(ROOT/'files.json',recursive=False)
    print('BUNDLE',len(hashes),dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':build()
