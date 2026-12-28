"""Independent post-run audit. Read object transforms and evaluate first episodes only."""
from collections import Counter
import json, csv, hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from audit44 import audit, paired, NAMES, audit_grasps
from learn45 import label,counts
from worker45 import logits
from contact45 import strong_contact
from protocol45 import ROUNDS,METHODS,split_plan

ROOT=Path('runs')
OUT=ROOT/'v045_report'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def checked(run):
    d=ROOT/run
    logtext=Path('logs',run+'.log').read_text(errors='replace')
    assert 'Out of GPU memory' not in logtext and 'COMPLETE44' in logtext
    rows=audit(d)
    log=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
    cfg=json.loads((d/'config.json').read_text())
    if 'head' in cfg:assert cfg['head']==digest(ROOT/'v045_train'/'head.npz')
    if 'sensors' in cfg:assert cfg['sensors']==digest(ROOT/'v045_train'/'sensors.npz')
    with np.load(ROOT/'v045_train'/'head.npz',allow_pickle=False) as data:full=dict(data)
    with np.load(ROOT/'v045_train'/'sensors.npz',allow_pickle=False) as data:sensors=dict(data)
    xyz=np.load(d/'brick_xyz.npy')
    initial=json.loads((d/'initial.json').read_text())
    for i,r in enumerate(rows):
        line=[x for x in log if x['i']==i]
        arm=r['variant']
        r['controller']=cfg['files']['control45']
        r['motion']=cfg['files']['bench44']
        r['round']=next((k+1 for k,l in enumerate(ROUNDS) if r['seed'] in l),0)
        if r['case']=='legacy':assert not any(x['stress'] for x in line)
        p=xyz[:r['steps']-1,i]
        r['grasps']=audit_grasps([dict(x,stage='observe') if x['stage'] in ('secure','verify') else x
                                  for x in line],p)
        papers=np.array([initial[k+'_paper'][i][:3] for k in ('pink','yellow','green')])
        r['last_position_in_range']=(abs(p[-1]-papers)<[.08,.12,.04]).all(1).tolist()
        r['checks']=[]
        r['events']=[e for e in r['events'] if e['kind']!='decision']
        for j,x in enumerate(line):
            if not j:continue
            phase='grasp' if any(e['kind']=='grasp' for e in x['events']) else ('carry' if line[j-1]['stage']=='carry' else None)
            if not phase:continue
            a=x['arm']
            c=x['color']
            assert line[j-1]['arm']==a
            event=next((e for e in x['events'] if e['kind'] in ('grasp','lost_contact')),None)
            pred=event is not None and event['verdict'] not in ('loaded','wrong_color')
            y,dist,h=label(x)
            obj=x['objects'][NAMES[c]+'_brick']
            cos=1-2*(obj[3]**2+obj[4]**2)
            score=next((e for e in x['events'] if e['kind']=='decision'),None)
            rec=dict(step=5*j,phase=phase,arm=a,color=NAMES[c],attempt=x['attempt'],leg=x['leg'],truth=y,
                     recover=bool(pred),height_mm=float(h[c]*1000),pad_mm=float(dist[c]*1000),
                     up_cos=cos,tip_risk=bool(event and event.get('tip_risk')),score=None)
            if score:
                head=full if arm in ('intact','guarded') else sensors
                values=np.asarray(score['features'])
                assert abs(expit(logits(head,values))-score['prob'])<1e-6
                assert (score['prob']>=head['threshold'])==score['recover']
                keep=arm=='guarded' and score['recover'] and strong_contact(
                    x['obs'][7*a+6]-line[j-1]['sent'][-1][7*a+6],score['rule'])
                assert bool(keep)==any(e['kind']=='retain' for e in x['events'])
                assert (score['recover'] and not keep)==pred
                rec.update(score=score['prob'],rule=score['rule'],
                           sensors_same_frame=bool(expit(logits(sensors,values[:10]))>=sensors['threshold']))
            else:assert arm not in ('sensors','intact','guarded') or event and event['verdict']=='wrong_color'
            r['checks'].append(rec)
        # A tip can leave the original bottom face elevated even on the table.
        # Summarize one event per pick. Keep the strict earlier height-only test as a separate field.
        r['losses']=[]
        for g in r['grasps']:
            ck=[x for x in r['checks'] if g['begin']<=x['step']<=g['end']]
            if not ck:continue
            down=[x for x in ck if x['height_mm']<12 and x['truth']]
            lifted=max(g['peak_mm'])>=20 or any(x['height_mm']>=20 for x in ck)
            if not down or not lifted:continue
            fallen=down[0]
            side=next((x for x in down if x['up_cos']<.35),None)
            alarm=next((x for x in ck if x['recover'] and x['truth']),None)
            r['losses'].append(dict(color=g['color'],type='tilt' if side else 'drop',step=fallen['step'],
                                    detected=alarm['step'] if alarm else None,tip_risk=any(x['tip_risk'] for x in ck),
                                    regrasp=any(x['step']>g['end'] and x['color']==g['color'] and x['phase']=='grasp'
                                                and not x['truth'] for x in r['checks']),
                                    on_paper=bool(r['last_position_in_range'][NAMES.index(g['color'])])))
        r['false_alarms']=sum(int(x['recover'] and not x['truth']) for x in r['checks'])
    return rows

def dump(name,rows,extra=None):
    OUT.mkdir(exist_ok=True)
    (OUT/(name+'.json')).write_text(json.dumps(dict(rows=rows,extra=extra),indent=2,allow_nan=False))
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['run','slot','round','seed','variant','case','success','steps','max_axis_mm','retries','guard','secure',
                    'drops','tipped','alarms','false_alarms','last_RYG_in_range'])
        for r in rows:
            e=r['events']
            w.writerow([r['run'],r['i'],r['round'],r['seed'],r['variant'],r['case'],int(r['success']),r['steps'],
                        round(r['max_axis_mm'],3),sum(x['kind']=='plan' and x['attempt']==2 for x in e),
                        sum(x['kind']=='out_of_reach' for x in e),sum(x['kind']=='secure' for x in e),
                        sum(x['type']=='drop' for x in r['losses']),sum(x['type']=='tilt' for x in r['losses']),
                        sum(x['recover'] for x in r['checks']),r['false_alarms'],''.join(str(int(u)) for u in r['last_position_in_range'])])
    for a in dict.fromkeys(x['variant'] for x in rows):
        items=[x for x in rows if x['variant']==a]
        ck=[c for x in items for c in x['checks']]
        print(name,a,[x['steps'] if x['success'] else '-' for x in sorted(items,key=lambda v:v['i'])],
              'success',sum(x['success'] for x in items),'checks',counts(np.array([x['truth'] for x in ck]),np.array([x['recover'] for x in ck])))
        for x in items:
            if x['losses']:print(x['seed'],x['losses'])

def run(prefix,parts=('a','b')):
    rows=[]
    for part in parts:
        for i in range(4):
            name=prefix+part+'_'+str(i)
            cfg=json.loads((ROOT/name/'config.json').read_text())
            assert all(cfg[k]==v for k,v in split_plan(i,part).items())
            rows.extend(checked(name))
    assert len({r['controller'] for r in rows})==len({r['motion'] for r in rows})==1
    for title,group in [('random',[r for r in rows if r['round']]),('probes',[r for r in rows if not r['round']])]:
        if not group:continue
        pairs=[paired(group,a,'intact') for a in METHODS[:-1]]
        for p in pairs:print(p)
        dump(title if len(parts)==2 else title+'_'+parts[0],group,pairs)
        if title=='random':
            scores={}
            for m in METHODS:
                scores[m]=[sum(r['success'] for r in group if r['variant']==m and r['round']==k) for k in [1,2,3]]
            print('rounds',scores)
            if len(parts)==2:
                assert len(group)==48
                (OUT/'rounds.json').write_text(json.dumps(dict(rounds=ROUNDS,success=scores,pairs=pairs),indent=2))

if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ['development','v045_split']:
        if name=='development':dump(name,[x for u in ('arm','fix','gate','stress') for x in checked('v045_'+u)])
        elif name in ('a','b'):run('v045_split',(name,))
        else:run(name)
