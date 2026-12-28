"""Exploratory offline wrist-history check. No intervention in the scored controller."""
import json
from collections import defaultdict
from pathlib import Path
from replay45 import events
from contact45 import pulse


def evaluate(dirs):
    out=[]
    for d in dirs:
        if not (d/'trace.jsonl').is_file() or not (d/'results.json').is_file():
            continue
        byslot=defaultdict(list)
        for r in map(json.loads,(d/'trace.jsonl').read_text().splitlines()):
            byslot[r['i']].append(r)
        for e in events(d):
            seq=byslot[e['i']]
            j=e['step']//5
            x=seq[j]
            a,c=seq[j-1]['arm'],e['color']
            window=seq[max(0,j-3):j+1]
            if any(r['arm']!=a or r['color']!=c for r in window[:-1]):
                continue
            gap=x['obs'][a*7+6]-seq[j-1]['sent'][-1][a*7+6]
            values=[r['wrist'][a][c] for r in window]
            flag=pulse(values,gap)
            out.append(dict(**e,attempt=seq[j-1]['attempt'],leg=seq[j-1]['leg'],
                            wrist=values,gap=gap,candidate=flag))
    grouped=defaultdict(list)
    for x in out:
        grouped[tuple(x[k] for k in ('run','i','color','leg','attempt'))].append(x)
    def stats(groups):
        return {method:dict(tp=sum(any(x[method] and x['tipped'] for x in g) for g in groups),
                            tipped=sum(any(x['tipped'] for x in g) for g in groups),
                            fp=sum(any(x[method] for x in g) and not any(x['tipped'] for x in g) for g in groups),
                            total=len(groups))
                for method in ('tip_risk','candidate')}
    return dict(checks=stats([[x] for x in out]),picks=stats(list(grouped.values())),
                examples=[x for x in out if x['tipped'] or x['candidate'] or x['tip_risk']])


if __name__=='__main__':
    base=Path('runs')
    groups=dict(archive=sorted(base.glob('v044_*')),
                development=[base/('v045_'+x) for x in ('arm','gate','fix','stress')],
                formal=sorted(base.glob('v045_split[ab]_[0-3]')),
                followup=[base/'v045_post_intact',base/'v045_post_guarded2'])
    report={}
    for name,dirs in groups.items():
        if name=='followup' and not all((d/'brick_xyz.npy').is_file() for d in dirs):
            continue
        r=report[name]=evaluate(dirs)
        print(name, r['checks'], r['picks'])
        for x in r['examples']:
            print(x['seed'],x['step'], x['tipped'],x['candidate'],x['tip_risk'])
    (base/'v045_report'/'roll.json').write_text(json.dumps(report,indent=2,allow_nan=False))
