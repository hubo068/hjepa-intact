"""Standard library verification for local or remote V0.5.4 old sim replay results."""
from pathlib import Path
import argparse,csv,json,hashlib,tarfile
from collections import Counter

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(root,pack=False):
    def obj(name):
        return json.loads((root/name).read_text(encoding='utf8'))
    def rows(name):
        with (root/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
    sp=obj('split.json')
    used=set()
    for k,s in sp.items():
        assert sorted(s['dev']+s['val']+s['holdout'])==list(range(s['n']))
        assert len(s['val'])*5==s['n'] and len(s['holdout'])*10==s['n']
        used.update((k,i) for i in s['dev']+s['val'])
    integrity=rows('integrity.csv')
    assert len(integrity)==len(used)==99
    for name in ('integrity.csv','actions.csv'):
        records=rows(name)
        assert len(records)==99 and {(r['task'],int(r['episode'])) for r in records}==used
    assert len({r['payload'] for r in integrity})==99
    assert all(not float(r['delta1_max']) and not float(r['jaw_twin']) for r in integrity)
    assert all(float(r['joint_jump_max'])>1 for r in rows('actions.csv'))
    video=obj('video.json')
    assert video['episodes']==99 and video['streams']==297 and video['frames']==3*sum(int(r['n']) for r in integrity)
    q=obj('button_scores.json')
    assert q['source']['predictions_sha256']==digest(root/'button_predictions.json')
    bb=rows('button_scores.csv')
    for split in ('dev','val'):
        for method,d in q[split].items():
            group=[r for r in bb if (r['part'],r['method'])==(split,method)]
            assert d['n']==len(group) and d['matches']==sum(r['pressed']==r['goal'] for r in group)
        d=obj('fruit_scores.json')[split]
        group=[r for r in rows('fruit_episodes.csv') if r['part']==split]
        assert d['n']==len(group) and d['three_in_region']==sum(int(r['end_count'])==3 for r in group)
    review=rows('fruit_review.csv')
    for sub in ('all','visible'):
        v=[r for r in review if sub=='all' or r['reference']!='unknown']
        d=obj('review.json')[sub]
        assert len(v)==d['n'] and sum(r['assigned']==r['reference'] for r in v)==d['median']
    if pack:
        scripts=Path(__file__).resolve().parent
        listing=dict(files={p.name:digest(p) for p in root.iterdir() if p.is_file() and p.name!='files.json'},
                     code={p.name:digest(p) for p in scripts.glob('replay57*.py')})
        (root/'files.json').write_text(json.dumps(listing,indent=1),encoding='utf8')
        archive=Path('runs/v054_replay_results.tar.gz')
        with tarfile.open(archive,'w:gz') as tar:
            for name in sorted(list(listing['files'])+['files.json']):
                tar.add(root/name,arcname='v054_replay/'+name,recursive=False)
        print('PACK',archive,digest(archive))
    manifest=obj('files.json')
    assert all(digest(root/k)==d for k,d in manifest['files'].items())
    scripts=Path(__file__).resolve().parent
    for k,d in manifest['code'].items():
        assert digest(scripts/k)==d, k
    print('VERIFIED',len(manifest['files']),'results',len(manifest['code']),'scripts',len(used),'tracks',video['frames'],'video frames')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results/runs/v054_replay'))
    p.add_argument('--pack',action='store_true')
    args=p.parse_args()
    audit(args.root,args.pack)
