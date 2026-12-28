"""Preserve the primary 100 and separately tabulate the first 100 settled matches."""
import csv,json
from collections import Counter
import numpy as np
from lane50 import OUT,JOBS,SAMPLE,complete
from reserve50 import verify_plan
from settle50 import selection,reserve
from factorial50 import heads,inspect_job,summarize,ORDER,CACHE
from pairsplot50 import draw,prepare

def plan():
    verify_plan()
    p=json.loads((OUT/'settled_plan.json').read_text())
    jobs=p['jobs']
    assert jobs==(JOBS+list(reserve()))[:len(jobs)]
    assert all(complete(j['name']) for j in jobs)
    items,seeds=selection(jobs)
    assert items==p['all'] and seeds==p['selected'] and len(set(seeds))==100
    assert max(r['preaction_cmd_delta'] for r in items)<1.e-6
    return jobs,items,seeds

def compare(rows,seeds):
    data=[r for r in rows if r['seed'] in seeds]
    assert len(data)==len(seeds)*4
    if not seeds:return {'n':0}
    return summarize(data,seeds)

def compact(r):
    if not r['n']:return r
    return dict(n=r['n'],success={k:v['success'] for k,v in r['methods'].items()},effects=r['effects'],
                paired=r['paired'],patterns=r['patterns'])

def main():
    jobs,items,seeds=plan()
    models=heads()
    rows=[]
    CACHE.mkdir(exist_ok=True)
    for j in jobs:
        batch=inspect_job(j,models)
        (CACHE/(j['name']+'.json')).write_text(json.dumps(batch,allow_nan=False))
        rows.extend(batch)
    assert len(rows)==len(items)*4
    primary=json.loads((OUT/'factorial.json').read_text())
    assert compact(compare(rows,SAMPLE))==compact(primary)
    original=[s for s in seeds if s in SAMPLE]
    extra=[s for s in seeds if s not in SAMPLE]
    unmatched=[s for s in SAMPLE if s not in seeds]
    result=compare(rows,seeds)
    assert result['ranges']['settled_mm']['max']<=.01
    subsets={'primary_matched':original,'primary_mismatch':unmatched,'new_matched':extra}
    subsets['all_supplement']=[r['seed'] for r in items if r['set']=='supplement']
    result['subsets']={k:compact(compare(rows,v)) for k,v in subsets.items()}
    result['included_seeds']=seeds
    result['attempted']=len(items)
    result['total_episodes']=len(rows)
    result['primary_start']={}
    for k in ('start_mm','start_deg','preaction_cmd_delta','nearest_mm','step20_mm','step20_deg'):
        values=[x[k] for x in items if x['set']=='primary']
        result['primary_start'][k]=dict(min=min(values),median=float(np.median(values)),max=max(values))
    result['max_included_deg']=max(x['step20_deg'] for x in items if x['included'])
    result['mismatch_spacing_mm']=[r['nearest_mm'] for r in items if r['seed'] in unmatched]
    result['supplement_included']=len(extra)
    result['supplement_attempted']=len(items)-100
    result['first_100_matched']=len(original)
    (OUT/'settled100.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with (OUT/'settled100.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','source','method','success','steps','run','slot','retries','corrections','end'])
        for r in rows:
            if r['seed'] not in seeds:continue
            w.writerow([r['seed'],'primary' if r['seed'] in SAMPLE else 'supplement',r['variant'],
                        int(r['success']),r['steps'],r['run'],r['i'],r['retries'],r['corrections'],r['failure']])
    with (OUT/'supplement.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','included','matched','method','success','steps','run','slot','end'])
        eligibility={r['seed']:r['matched'] for r in items}
        for r in rows:
            if r['seed'] in SAMPLE:continue
            w.writerow([r['seed'],int(r['seed'] in seeds),int(eligibility[r['seed']]),r['variant'],
                        int(r['success']),r['steps'],r['run'],r['i'],r['failure']])
    with (OUT/'settled100.csv').open(newline='') as f:
        draw(*prepare(csv.DictReader(f),result),matched=True).save(OUT/'settled100.png')
    print('included',len(original),len(extra),'attempted',len(items),'episodes',len(rows))
    print('matched',compact(result))
    print('subsets',{k:[x['n'],x.get('success')] for k,x in result['subsets'].items()})

if __name__=='__main__':main()
