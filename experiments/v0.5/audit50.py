"""V0.5 first-episode audit. Physics labels are read only here and in offline fitting."""
from collections import Counter,defaultdict
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from audit44 import audit,paired,NAMES as COLORS
from context50 import Memory,vector,names,MODES
from control50 import HEADS,VERIFY
from contact45 import strong_contact
from execute50 import bounded,LINEAR
from actor43 import DIMS
from learn45 import label
from protocol50 import NAMES,SEEDS,CASES
from verifier50 import verify
from worker45 import predict
from detail45 import confusion

ROOT=Path('runs')
OUT=ROOT/'v050_report'


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def heads():
    result={}
    for k in MODES:
        with np.load(Path('weights/v050')/(k+'.npz'),allow_pickle=False) as h:result[k]=dict(h)
        assert tuple(result[k]['names'])==names(k)
    return result


def on(x,c):
    obj=np.array(x['objects'][COLORS[c]+'_brick'][:3])
    paper=np.array(x['objects'][('pink','yellow','green')[c]+'_paper'][:3])
    return bool((np.abs(obj-paper)<[.08,.12,.04]).all())


def scan(r,seq,models):
    method=r['variant']
    phase=Counter()
    memory=Memory()
    verdicts=[]
    decisions=[]
    motions=[]
    tracking=[]
    skills=[]
    unknown=Counter()
    verified=set()
    pending={}
    previous=None
    for t,x in enumerate(seq):
        assert t==x['q']
        state=np.asarray(x['obs'])
        old=np.asarray(previous['sent']) if t else None
        ph=memory.observe(t,state,x['det'],x['wrist'],old[-1] if t else None)
        np.testing.assert_array_equal(ph,x['phase50'])
        phase[str(memory.tracker.last['stage'])]+=1
        for e in x['events']:
            kind=e['kind']
            if kind=='motion':
                a=e['arm']
                sel=slice(a*3,a*3+3)
                start=old[-1,DIMS]
                velocity=old[-1,DIMS]-old[-2,DIMS]
                sent=np.asarray(x['sent'])
                end=sent[-1,DIMS]
                np.testing.assert_array_equal(end[sel],e['reference'][-1])
                actor=e.get('actor')
                assert (actor is None)==(method in LINEAR)
                target=bounded(start,velocity,end,a,actor)
                np.testing.assert_allclose(sent[:,DIMS[sel]],target[:,sel],atol=1e-7,rtol=0)
                assert e['axis_mm']<=2.00001
                motions.append({k:e[k] for k in ('primitive','axis_mm','branch','history_effect_mm','task_effect_mm') if k in e})
            if kind=='decision':
                a=e['arm']
                c=COLORS.index(e['color'])
                ctx=memory.context(a,c,e['phase'])
                assert e['history_q']==t-1 and a==previous['arm']
                np.testing.assert_allclose(e['base'][10:],ctx['history']+ctx['task'],atol=1e-7)
                assert HEADS[method]==e['source']
                preds={}
                for k in MODES:
                    if k!='noactor' and e['actors'] is None:continue
                    v=vector(k,e['base'],e['actors'])
                    preds[k]=predict(models[k],v)['prob']
                    if k==e['source']:
                        np.testing.assert_allclose(v,e['features'],atol=1e-7)
                        assert abs(preds[k]-e['prob'])<1e-7
                assert e['recover']==(e['prob']>=.5)
                assert e['retain']==(e['recover'] and strong_contact(ctx['gap'],e['rule']))
                assert e['stop']==(e['recover'] and not e['retain'])
                y,b,h=label(dict(x,arm=a))
                decisions.append(dict(step=t*5,phase=e['phase'],color=c,mode=e['source'],
                    truth=y,raw=e['recover'],keep=e['retain'],stop=e['stop'],rule=e['rule'],
                    scores=preds,gap=ctx['gap'],height_mm=h[c]*1000,pad_mm=b[c]*1000))
            if kind=='skill':skills.append(e['name'])
            if kind in ('grasp','lost_contact'):
                c=COLORS.index(e['color'])
                y,b,h=label(dict(x,arm=e['arm']))
                verdicts.append(dict(step=t*5,kind=kind,color=c,verdict=e['verdict'],
                                     empty=y,height_mm=h[c]*1000,pad_mm=b[c]*1000))
            if kind in ('released','already_on_paper') and e['leg']!='handoff':
                c=COLORS.index(e['color'])
                pending[c]=len(tracking)
                tracking.append(dict(step=t*5,color=c,source=kind,in_range=on(x,c),
                                    status='unknown' if method in VERIFY else 'assumed',at=None))
            if kind=='verification':
                c=e['item']
                assert c in pending
                rec=verify([u['det'] for u in seq[t-2:t+1]],c,e['goal'])
                assert rec['status']==e['status'] and rec['reason']==e['reason']
                if e['status']=='unknown':
                    unknown[e['reason']]+=1
                else:
                    tracking[pending.pop(c)].update(status=e['status'],at=t*5,in_range_at_check=on(x,c))
                    if e['status']=='confirmed':verified.add(c)
        assert sorted(verified)==x['verified']
        if method in VERIFY:assert sorted(pending)==x['unresolved']
        previous=x
    r.update(phases=phase,checks=decisions,motions=motions,verification=tracking,verified=sorted(verified),
             uncertainty=unknown,contacts=verdicts,skills=skills,final_stage=seq[-1]['stage'],
             last_in_range=[on(seq[-1],c) for c in range(3)],perturbed=sum(bool(x['stress']) for x in seq),
             retries=sum(e['kind']=='plan' and e['attempt']>1 for e in r['events']),
             corrections=sum(e['kind']=='requeue' for e in r['events']))
    r['events']=[e for e in r['events'] if e['kind'] not in ('motion','verification','decision','skill')]
    return r


def load_run(name,models,folder=None,seeds=SEEDS,cases=CASES):
    d=ROOT/(folder or ('v050_'+name))
    log=Path('logs',d.name+'.log').read_text(errors='replace')
    assert 'COMPLETE44' in log and 'Out of GPU memory' not in log and 'Traceback (most recent call last)' not in log
    cfg=json.loads((d/'config.json').read_text())
    assert cfg['seeds']==seeds and cfg['cases']==cases and cfg['variants']==[name]*len(seeds)
    for k,h in cfg['snapshot'].items():assert digest(k)==h,k
    for k,h in cfg['files'].items():assert digest('src/'+k+'.py')==h,k
    rows=audit(d)
    slots=defaultdict(list)
    for x in map(json.loads,(d/'trace.jsonl').open()):slots[x['i']].append(x)
    for r in rows:
        scan(r,slots[r['i']],models)
        r['set']='fresh' if folder or r['i']<5 else 'probe'
    return rows


def aggregate(rows):
    ck=[x for r in rows for x in r['checks']]
    motion=[x for r in rows for x in r['motions']]
    checks=[x for r in rows for x in r['verification']]
    return dict(n=len(rows),success=sum(r['success'] for r in rows),
        steps=[r['steps'] if r['success'] else None for r in rows],
        packets=len(motion),changed=sum(x['axis_mm']>1e-6 for x in motion),
        mean_axis_mm=float(np.mean([x['axis_mm'] for x in motion])) if motion else None,
        active_phases=sum(sum(v for k,v in r['phases'].items() if k!='None') for r in rows),
        queries=sum(sum(r['phases'].values()) for r in rows),
        decisions={key:confusion([(bool(x['truth']),x[key]) for x in ck]) for key in ('raw','stop')},
        same_input={key:confusion([(bool(x['truth']),x['scores'][key]>=.5) for x in ck if key in x['scores']]) for key in MODES},
        verification=Counter(x['status'] for x in checks),
        false_confirm=sum(x['status']=='confirmed' and not x['in_range_at_check'] for x in checks),
        false_reject=sum(x['status']=='rejected' and x['in_range_at_check'] for x in checks),
        corrections=sum(r['corrections'] for r in rows),retries=sum(r['retries'] for r in rows))


def main(methods,stem):
    rows=[]
    models=heads()
    groups={}
    for m in methods:
        batch=load_run(m,models)
        rows.extend(batch)
        groups[m]=dict(fresh=aggregate(batch[:5]),probes=aggregate(batch[5:]),all=aggregate(batch))
        print(m,groups[m]['all']['steps'],groups[m]['all']['verification'],groups[m]['all']['corrections'])
    pairs={}
    for a,b in list(zip(NAMES,NAMES[1:8]))+[('noactor','masked'),('headonly','full'),('noactor','headonly'),
               ('masked','full'),('rules','verified'),('geometry','full'),('noactor','full')]:
        if a not in methods or b not in methods:continue
        pairs[a+'__'+b]={k:paired([r for r in rows if r['set']==k],a,b) for k in ('fresh','probe')}
    seeds=json.loads((OUT/'learning.json').read_text())['split']
    assert set(SEEDS[:5]).isdisjoint(seeds['fit']['seeds']+seeds['hold']['seeds'])
    (OUT/(stem+'.json')).write_text(json.dumps(dict(groups=groups,pairs=pairs,seeds=SEEDS,rows=rows),
                                               indent=1,allow_nan=False))
    with (OUT/(stem+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','set','seed','case','success','steps','retries','corrections','checked','rejected',
                    'unknown','assumed','unloaded_alerts','false_alerts','changed_packets','last_stage'])
        for r in rows:
            stats=aggregate([r])
            v=stats['verification']
            dec=stats['decisions']['stop']
            w.writerow([r['variant'],r['set'],r['seed'],r['case'],int(r['success']),r['steps'],r['retries'],
                    r['corrections'],v['confirmed'],v['rejected'],v['unknown'],v['assumed'],dec['tp'],dec['fp'],
                    stats['changed'],r['final_stage']])


if __name__=='__main__':
    main(sys.argv[1:] or NAMES,'partial' if sys.argv[1:] else 'ablation')
