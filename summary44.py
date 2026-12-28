"""Build the experiment manifest, matched tables and physical recovery checks on A10."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from audit44 import audit,paired,report,NAMES
from protocol44 import settings

ARMS=['rules','waypoint','recovery','both']
ROOT=Path('runs')
DEST=ROOT/'v044_report'

def measure(r):
    # Verify the intended block's last pre-terminal contact, not a pose after auto-reset.
    folder=ROOT/r['run']
    xyz=np.load(folder/'brick_xyz.npy')[:r['steps']-1,r['i']]
    init=json.loads((folder/'initial.json').read_text())
    paper=np.array([init[k+'_paper'][r['i']][:3] for k in ('pink','yellow','green')])
    r['last_xyz']=xyz[-1].tolist()
    r['paper_xyz']=paper.tolist()
    r['last_within_position']=(np.abs(xyz[-1]-paper)<[.08,.12,.04]).all(1).tolist()
    r['slips']=[]
    r['tipped']=[]
    history=[x for x in map(json.loads,(folder/'trace.jsonl').read_text().splitlines()) if x['i']==r['i']]
    for j,g in enumerate(r['grasps']):
        if not g['slip_step']:
            # Separate post-hoc check for objects resting sideways. Root Z alone misses those.
            if g['highest'] and g['held'] and 'lost_contact' in g['feedback']:
                c=NAMES.index(g['highest'])
                for row in history:
                    t=5*row['q']
                    if not g['peak_step']<t<=g['end']:continue
                    p=row['objects'][g['highest']+'_brick']
                    cos=1-2*(p[3]**2+p[4]**2)
                    root_mm=1000*(p[2]-float(xyz[19,c,2]))
                    center_mm=root_mm+20*(cos-1)
                    if cos<.35 and center_mm<12:
                        r['tipped'].append(dict(color=g['highest'],step=t,root_mm=root_mm,
                            center_mm=center_mm,axis_cos=cos))
                        break
            continue
        color=g['highest']
        c=NAMES.index(color)
        later=r['grasps'][j+1:]
        raised=[v for v in later if v['color']==color and v['peak_mm'][c]>=20]
        good=(abs(xyz-paper)<[.08,.12,.04]).all(2)[:,c]
        d=np.diff(np.r_[0,good.astype(int),0])
        spans=list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))
        held=bool(raised and any(k>=raised[0]['begin']-1 and v-k>=10 for k,v in spans))
        detected=next((e['step'] for e in r['events'] if e['kind']=='lost_contact' and e['color']==color and g['begin']<=e['step']<=g['end']+10),None)
        r['slips'].append(dict(color=color,peak_mm=g['peak_mm'][c],peak_step=g['peak_step'],
          drop_step=g['slip_step'],detected=detected,regrasp=bool(raised),placed_10=held,
          rise_again_mm=max([v['peak_mm'][c] for v in raised],default=None)))
    r['recovery']=list(e for e in r['advice'] if e['kind']=='recovery')
    r['out_of_reach']=[e['step'] for e in r['events'] if e['kind']=='out_of_reach']
    return r

def load(*names):
    return [measure(r) for name in names for r in audit(ROOT/('v044_'+name))]

def write(group,rows,pairs=None):
    with (DEST/(group+'.json')).open('w') as f:
        json.dump(dict(rows=rows,pairs=pairs),f,indent=2,allow_nan=False)
    with (DEST/(group+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['run','slot','seed','case','variant','success','steps','max_axis_mm','wrong_pick','slips',
                    'regrasped_slips','placed_slips','carry_dz_mm','recovery_action','retry_dx_mm','reach_guard_steps'])
        for r in rows:
            w.writerow([r['run'],r['i'],r['seed'],r['case'],r['variant'],int(r['success']),r['steps'],
                        round(r['max_axis_mm'],3),sum(g['wrong'] for g in r['grasps']),len(r['slips']),
                        sum(s['regrasp'] for s in r['slips']),sum(s['placed_10'] for s in r['slips']),
                        ' '.join(str(round(e['dz_mm'],3)) for e in r['advice'] if e['kind']=='carry'),
                        ' '.join(e['decision'] for e in r['recovery']),' '.join(str(round(e['dx_mm'],3)) for e in r['recovery']),
                        ' '.join(map(str,r['out_of_reach']))])
    report(rows)
    if pairs:print(pairs)

def development():
    old=load('old_a','old_b','old_c')
    dev=load('dev_a','dev_b2','dev_c2')
    write('development',old+dev,[paired(dev),paired(old+dev,'original','rules')])
    write('pilot',load('fr'))

def fixed():
    rows=[]
    for arm in ARMS:
        name='fixed_'+arm
        cfg=json.loads((ROOT/('v044_'+name)/'config.json').read_text())
        for key in ('seeds','cases','variants'):
            param=dict(seeds='SEEDS44',cases='CASES44',variants='VAR44')[key]
            assert ','.join(map(str,cfg[key]))==settings(arm)[param]
        rows+=load(name)
    assert len({r['control_hash'] for r in rows})==1
    novel=[r for r in rows if r['i']>=6]
    known=[r for r in rows if r['i']<6]
    assert len(novel)==24 and len(known)==24
    write('generalization',novel,[paired(novel)])
    write('recovery',known,[paired(known,a,b) for a,b in [
        ('rules','waypoint'),('rules','recovery'),('recovery','both'),('waypoint','both'),('rules','both')]])
    for title,group in [('new',novel),('known',known)]:
        for variant in ARMS:
            x=[r for r in group if r['variant']==variant]
            if not x:continue
            z=[a['dz_mm'] for r in x for a in r['advice'] if a['kind']=='carry']
            u=[a for r in x for a in r['recovery']]
            print(title,variant,'carry',len(z),np.round(np.percentile(z,[0,50,100]),3) if z else '-',
                  'recovery',[(e['decision'],round(e['dx_mm'],3)) for e in u],
                  'max axis',round(max(r['max_axis_mm'] for r in x),3))

if __name__=='__main__':
    import sys
    DEST.mkdir(exist_ok=True)
    for group in sys.argv[1:] or ['development','fixed']:
        if group=='development':development()
        elif group=='fixed':fixed()
        elif group=='speed':
            rows=load('speed')
            write('speed',rows,[paired(rows)])
        elif group=='delay':
            rows=load('delay')
            other=[x for x in load('fixed_recovery') if x['i']<len(rows)]
            write('delay',rows+other,[paired(rows+other,'delay','recovery')])
        else:raise ValueError(group)
