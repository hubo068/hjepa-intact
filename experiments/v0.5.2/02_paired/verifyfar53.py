"""Read-only check of the independent, far-reach evidence."""
from pathlib import Path
import csv,hashlib,json,sys
def main(base):
    base=Path(base).resolve()
    d=base/'runs/v052far_report'
    read=lambda f:json.loads((base/f).read_text(encoding='utf8'))
    files=read(d/'files.json')
    for k,h in files.items():
        p=(base/k).resolve()
        if not p.is_relative_to(base) or hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError(k)
    r=read(d/'results.json')
    far=read('logs/v052far_plan.json')
    first=read('logs/v052p_plan.json')
    ids=far['split']['test']
    assert len(set(ids))==20 and not set(ids).intersection(sum(first['split'].values(),[]))
    assert len(far['jobs'])==20
    assert len(read('logs/v052far_start.json')['repeat'])==4
    for title in ('regression','challenge'):
        panel=r[title]
        with (d/(title+'.csv')).open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==(200 if title=='challenge' else 80)
        desired=ids if title=='challenge' else first['split']['test']
        for g,v in panel['summary'].items():
            trials=[q for q in rows if q['label']==g]
            assert len(trials)==40 and {(int(q['seed']),int(q['color'])) for q in trials}=={(s,c) for s in desired for c in (0,2)}
            for k,z in [('success','wins'),('held140','held140'),('continuous','continuous'),('final','final')]:
                assert sum(q[k]=='True' for q in trials)==v[z], (title,g,z)
            assert v['continuous']<=v['held140']<=v['wins']
    print('Verified',len(files),'files, 200 independent challenge trials + 40 regression trials (40 existing controls reused)')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main(sys.argv[1] if len(sys.argv)>1 else 'results')
