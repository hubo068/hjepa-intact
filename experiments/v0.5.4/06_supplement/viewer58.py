"""Generate a standalone, read-only paired comparison from audited results.

Usage: python -B src/viewer58.py runs/v054s2_report
Reads dev_plus and fresh_plus. No robot states, private paths or network requests.
"""
import csv,json,sys
from pathlib import Path

def csv_rows(folder,stem):
    with (folder/(stem+'.csv')).open(newline='') as f:
        yield from csv.DictReader(f)

def load(folder):
    doc=json.loads((folder/'summary.json').read_text())
    pairs={g:{} for g in doc['groups']}
    for r in csv_rows(folder,'episodes'):
        pairs[r['group']][r['seed']]=dict(ok=r['passed']=='True',run=r['continuous']=='True',
            native=r['native']=='True',placement=r['placement']=='True',sep=int(r['sep_steps']),
            minmm=round(float(r['tcp_min_mm'])),timing=json.loads(r['anchors']),colors={})
    for r in csv_rows(folder,'pieces'):
        p=pairs[r['group']][r['seed']]
        p['colors'][r['color']]=[r[k]=='True' for k in ('target','lift','carry','stable','released','continuous','dip')]
    assert all(len(rows)==20 and all(len(r['colors'])==3 for r in rows.values()) for rows in pairs.values())
    return pairs

def main(root):
    results={s:load(root/(s+'_plus')) for s in ('fresh','dev')}
    template=Path(__file__).with_name('view58.html').read_text(encoding='utf-8')
    assert template.count('/*PAIRED*/{}')==1
    page=template.replace('/*PAIRED*/{}',json.dumps(results,separators=(',',':')))
    with (root/'pairs.html').open('x',encoding='utf-8') as f:f.write(page)

if __name__=='__main__':
    main(Path(sys.argv[1]))
