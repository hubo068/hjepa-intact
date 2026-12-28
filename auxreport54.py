"""Separate, exploratory paired origin control and evidence package."""
import json,numpy as np,tarfile,hashlib
from pathlib import Path
from collections import defaultdict
from audit54 import settled,inspect_job,save_rows,summarize,compare,CASES
from study51 import digest
from transfer54 import observed
from extra54 import longcheck
from net54 import world
OUT=Path('runs/v53aux_report')
def read(p):return json.loads(Path(p).read_text())
def main():
    plan=read('logs/v53aux_plan.json')
    primary=read('logs/v053_plan.json')
    assert digest('logs/v053_plan.json')==plan['primary']
    labels=('Direct','Full')
    OUT.mkdir(exist_ok=True)
    nodes=plan['jobs']+[j for j in primary['jobs'] if j['label']=='Full']
    samples,attempts,extra=[],[],[]
    poses=defaultdict(list)
    evidence={}
    replay={}
    for j in nodes:
        root=Path('runs',j['name'])
        name=j['label']
        cfg=read(root/'config.json')
        assert cfg['weights']==plan['model'] and cfg['verifier']==plan['verifier']
        for p in root.iterdir():
            if p.is_file():evidence[str(p)]=digest(p)
        assert len(list(observed(j)))==sum(len(r['attempts']) for r in read(root/'results.json'))
        extra.extend(longcheck(j))
        for r,aa,p in inspect_job(j,Path('.')):
            samples.append(r)
            attempts+=aa
            poses[r['seed']].append(p)
        traces=[r for r in map(json.loads,(root/'trace.jsonl').open()) if 'input' in r]
        d={k:np.asarray([r['input'][k] for r in traces],np.float32) for k in ['u','A','state','target','base']}
        raw=np.asarray([r['raw'] for r in traces])
        naive=np.asarray([r['unclipped_origin'] for r in traces])
        delta=(naive-d['base'])/.05 if name=='Full' else None
        cmd,ori,_=world(d,raw,delta)
        err=float(np.max(np.abs(cmd-np.asarray([r['policy_cmd'] for r in traces])[:,:,7:])))
        alter=np.linalg.norm(ori-d['target'],axis=1)*1.e3
        np.testing.assert_allclose(ori,[r['origin'] for r in traces],atol=1.e-6)
        assert err<.00002
        replay[j['name']]=dict(n=len(traces),max_abs=err,mean_shift_mm=float(alter.mean()),peak_shift_mm=float(alter.max()))
    matched=settled(poses)
    assert len(matched)==40 and len(samples)==80
    panel={k:{v['seed']:v for v in samples if v['label']==k} for k in labels}
    ids=primary['split']['test']
    for s in ids:
        for k in ['case','color','A','slot']:assert panel['Full'][s][k]==panel['Direct'][s][k]
    def group(case=None):return {k:summarize([r for r in p.values() if not case or r['case']==case]) for k,p in panel.items()}
    effect={}
    idsx=np.random.default_rng(540001).integers(40,size=(20000,40))
    for key in ['first','first_strict','final','final_last','retry']:
        effect[key]=compare(*[[panel[name][s][key] for s in ids] for name in labels],idsx)
    report=dict(protocol='Fixed camera origin Direct minus calibrated Full. Same weights, 40 paired layouts, no correction for multiple comparisons. Exploratory.',
         n_matched=sum(r['matched'] for r in matched),summary=group(),cases={k:group(k) for k in CASES},effects=effect,replay=replay)
    (OUT/'summary.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    for name,rows in [('episodes',samples),('attempts',attempts),('starts',matched),('supplement',extra)]:
        save_rows(OUT/(name+'.csv'),rows)
    from diagnostics54 import main as diagnosis
    diagnosis()
    from case54 import draw_case
    draw_case(OUT)
    from sensitivity54 import main as sensitivity
    sensitivity(OUT)
    print('MATCH',report['n_matched'])
    for g,s in report['summary'].items():print(g,s)
    print('paired',effect['final'])
    src=[Path('src')/k for k in ['aux54.py','aux54.sh','direct54.py','origin54.py','auxreport54.py','trial54.py','worker54.py','net54.py']]
    for p in src+[Path('src/diagnostics54.py'),Path('src/case54.py'),Path('src/sensitivity54.py')]:evidence[str(p)]=digest(p)
    files=[f for f in OUT.iterdir() if f.is_file() and f.name!='files.json']+[Path('logs/v53aux_plan.json')]
    for p in files:evidence[str(p)]=digest(p)
    sha=Path('logs/v53aux_evidence.sha256')
    with sha.open('w') as f:
        for name,code in sorted(evidence.items()):print(code,name,sep='  ',file=f)
    files.append(sha)
    (OUT/'files.json').write_text(json.dumps({str(p):digest(p) for p in files},indent=1))
    dest=Path('uploads/v53aux_review.tar.gz')
    with tarfile.open(dest,'w:gz') as f:
        for k in files+[OUT/'files.json']:f.add(k,recursive=False)
    print('BUNDLE',len(evidence),digest(dest))
if __name__=='__main__':main()
