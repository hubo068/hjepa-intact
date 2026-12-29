"""Check layout pairing, holdout separation, PDFs' adjacent Markdown report and result links.
Run locally with python -m experiments verify_report50.py or on A10 with python src/verify_report50.py.
No video, trajectory, or table from the robot test split is read.
"""
import csv,hashlib,json,re,math
from pathlib import Path
from collections import Counter

here=Path(__file__).resolve().parent
if here.name=='v0.5': here=here.parents[1]
server=here.name=='src'
root=here.parent if server else here
docs=root/'docs' if server else root/'reports/v0.5'
base=(root if server else root/'results')/'runs/v050_report'
order=('noactor','masked','headonly','full')

def read(key):
    return json.loads((base/(key+'.json')).read_text(encoding='utf-8'))
def table(key):
    with (base/(key+'.csv')).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def sample(stem,out,seeds,replay):
    assert len(set(seeds))==len(seeds)==100
    rows=table(stem)
    assert len(rows)==400
    lut={(x['method'],int(x['seed'])):x for x in rows}
    assert len(lut)==400
    data=read(out)
    assert data['n']==100 and data['order']==list(order)
    patterns=Counter()
    for s in seeds:
        group=[lut[m,s] for m in order]
        assert len({x['slot'] for x in group})==1
        assert all(x['success'] in ('0','1') and 1<=int(x['steps'])<=600 for x in group)
        patterns[''.join(x['success'] for x in group)]+=1
    assert patterns==data['patterns']
    rate=[sum(int(lut[k,s]['success']) for s in seeds) for k in order]
    assert rate==[data['methods'][m]['success'] for m in order]
    for ab,v in data['paired'].items():
        a,b=ab.split('__')
        w=sum(lut[a,s]['success']<lut[b,s]['success'] for s in seeds)
        l=sum(lut[a,s]['success']>lut[b,s]['success'] for s in seeds)
        assert v['up']==w and v['down']==l and v['pp']==w-l
        p=min(1.,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
        assert math.isclose(p,v['p'])
    n,a,b,f=rate
    for k,v in dict(action=(a+f-b-n)/2,recovery=(b+f-a-n)/2,interaction=f-a-b+n,joint=f-n).items():
        d=data['effects'][k]
        assert d['pp']==v and d['ci95'][0]<=v<=d['ci95'][1]
        assert d['up']+d['down']+d['tie']==100
    rep=read(replay)
    ev=table(replay)
    assert len(ev)==rep['all']['n']==sum(sum(d['summaries']['decisions']['stop'].values()) for d in data['methods'].values())
    assert rep['all']['stop_changed']==sum(x['stop36']!=x['stop41'] for x in ev)
    assert rep['all']['stop_changed']==rep['all']['better']+rep['all']['worse']
    assert all((x['method'],int(x['seed'])) in lut for x in ev)
    for m in order:
        c=data['methods'][m]['summaries']
        assert c['decisions']['stop']==rep[m]['confusion']['stop41' if m in ('headonly','full') else 'stop36']
        if m in ('noactor','headonly'):assert not c['changed']
    print(stem,rate,rep['validation'])
    return lut

def main():
    train=read('learning')['split']
    pilot=read('ablation')
    assert len(pilot['rows'])==len(table('ablation'))==96
    assert len({(r['variant'],r['seed']) for r in pilot['rows']})==96
    t,v=read('stages'),read('skillfit')
    assert t['split_sha256']==v['split_sha256'] and t['norm_sha256']==v['norm_sha256']
    if server:assert sha(root/'artifacts/v01/split.json')==v['split_sha256']
    assert [v['coverage'][k]['episodes'] for k in ('train','val')]==[361,45]
    original=read('plan100')['seeds']
    plan=read('settled_plan')
    assert set(original).isdisjoint(pilot['seeds']+train['fit']['seeds']+train['hold']['seeds'])
    extra=[x['seed'] for x in plan['all'] if x['set']=='supplement']
    assert extra==read('reserve_plan')['extra_stream'][:len(extra)]
    assert set(extra).isdisjoint(original+pilot['seeds']+train['fit']['seeds']+train['hold']['seeds'])
    candidates=[x['seed'] for x in plan['all'] if x['step20_mm']<=.01 and x['step20_deg']<=.01]
    matched=read('settled100')
    assert len(plan['all'])==len(table('settle'))==len(extra)+100
    assert plan['selected']==matched['included_seeds']==candidates[:100]
    assert len(set(plan['selected'])&set(original))==matched['first_100_matched']
    primary=sample('v050_paired100','factorial',original,'replay')
    second=sample('settled100','settled100',plan['selected'],'replay_settled')
    supplement=table('supplement')
    assert len(supplement)==4*len(extra)
    complete=dict(primary)
    complete.update({(r['method'],int(r['seed'])):r for r in supplement})
    assert len(complete)==matched['total_episodes']
    for k,x in second.items():
        assert all(complete[k][key]==x[key] for key in ('steps','success','run','slot'))
    assert len(table('factorial'))==100 and len(table('diagnostics'))==400
    for name in ('offline','closed','paired100','settled100','placement','retry'):
        assert (base/(name+'.png')).read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
    for name in ('placement','retry'):
        with (base/(name+'.mp4')).open('rb') as f:assert f.read(8)[4:]==b'ftyp'
    if not server:
        for line in (base/'checksums.sha256').read_text().splitlines():
            checksum,name=line.split()
            assert sha(base/name)==checksum,name
    if not server or (docs/'V05.md').is_file():
        md=(docs/'V05.md').read_text(encoding='utf-8')
        links=re.findall(r'\]\(([^)]+)\)',md)
        assert not [url for url in links if not (url.startswith('https://') or (docs/url).is_file())]
        assert 'V05.md' in ((docs if server else root)/'README.md').read_text(encoding='utf-8')
        assert not re.search('TODO|TBD|@@',md)
        print('verified links',len(links))
    print('V0.5 verified',len(complete)+96,'distinct episodes',len(extra),'supplementary layouts')

if __name__=='__main__':main()
