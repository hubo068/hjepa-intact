"""One local HTML table with trial-level comparisons. No raw camera frames."""
from pathlib import Path
import csv,sys,json
COL=['red','yellow','green']

def rows(root,stem):
    with (root/(stem+'.csv')).open(newline='') as f:return list(csv.DictReader(f))

def generate(root):
    data={}
    for r in rows(root,'episodes'):
        if r['split'] not in ('fresh','observe'):continue
        name=r['source']+r['sd'] if r['split']=='fresh' else 'Off'
        t={k:int(r[k]=='True') for k in ('passed','native','right','fixed60','retried','home','placement')}
        t.update(colors=[None]*3,limits=int(r['sep_steps']))
        data.setdefault(r['seed'],{})[name]=t
    def index(r):return r['seed'],r['source']+r['sd'] if r['split']=='fresh' else 'Off',COL.index(r['color'])
    checks={index(r):r for r in rows(root,'observer') if r['split'] in ('fresh','observe')}
    for r in rows(root,'pieces'):
        if r['split'] not in ('fresh','observe'):continue
        seed,name,k=index(r);o=checks[seed,name,k]
        label='通过' if r['passed']=='True' else next(title for key,title in [
            ('target','缺目标'),('found','未重定位'),('lift','拾取'),('carry','搬运'),('stable','放稳'),
            ('released','释放')] if r[key]!='True' and (key!='found' or r['attempted']=='True'))
        data[seed][name]['colors'][k]=[label,int(r['attempted']=='True'),o['truth'],o['label'],o['u']]
    assert len(data)==40 and all(len(v)==14 for v in data.values())
    assert all(None not in row['colors'] for v in data.values() for row in v.values())
    body=Path(__file__).with_name('view59.html').read_text(encoding='utf8')
    assert body.count('/*DATA*/{}')==1
    with (root/'paired.html').open('x',encoding='utf8') as f:
        f.write(body.replace('/*DATA*/{}',json.dumps(data,ensure_ascii=False,separators=(',',':'))))
if __name__=='__main__':generate(Path(sys.argv[1]))
