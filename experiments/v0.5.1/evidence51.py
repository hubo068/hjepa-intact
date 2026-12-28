"""Verify records, produce layout-paired contrasts and seal the small evidence bundle."""
import hashlib
import statistics
from pathlib import Path
from collections import defaultdict
import json
import itertools
import numpy as np
from audit51 import load,sha,save,OUT,table
from lane51 import HEADS,DEV

def paired(v1,v0):
    assert set(v1)==set(v0)
    roots=defaultdict(list)
    up=down=0
    for (s,c),value in sorted(v1.items()):
        d=int(value)-int(v0[s,c])
        roots[s].append(d)
        up+=d>0
        down+=d<0
    differences=np.array([np.mean(row)*100 for row in roots.values()])
    idx=np.random.default_rng(5208).integers(len(roots),size=(50000,len(roots)))
    draws=np.mean(differences[idx],axis=1)
    return dict(layouts=len(roots),n=len(v1),gain=up,loss=down,pp=float(differences.mean()),
                ci95_pp=np.percentile(draws,[2.5,97.5]).tolist() if np.ptp(differences)>0 else None)

def full():
    x=load(OUT/'bounded.json')
    p={m:{(r['seed'],0):r['success'] for r in x['rows'] if r['method']==m} for m in HEADS}
    return {a+' vs '+b:paired(p[a],p[b]) for a,b in
            [('skill_intact','skill_bc'),('task_intact','history_intact'),('skill_intact','task_intact'),
             ('task_bc','history_bc'),('skill_bc','task_bc'),('skill_intact','line'),('skill_intact','old')]}

def compare():
    x=load(OUT/'picks.json')
    p=defaultdict(dict)
    for r in x['rows']:
        k=r['mode']+'_'+r['label']
        key=r['seed'],r['color']
        if key in p[k]:raise ValueError('duplicate layout and colour')
        p[k][key]=r['success']
    comparisons=[('T3','T1'),('T2','skill_intact'),('T1','skill_intact'),('T3','skill_intact'),('T4','T3'),('T3','BC'),
                 ('BC','skill_bc'),('task_intact','history_intact'),('skill_intact','task_intact'),('skill_intact','skill_bc')]
    result={}
    for a,b in comparisons:
        result[a+' vs '+b]=paired(p['free_'+a],p['free_'+b])
    for mode in ('jaw','xyz'):
        for a,b in [('T3','skill_intact'),('BC','skill_bc'),('T3','BC')]:
            result[mode+' '+a+' vs '+b]=paired(p[mode+'_'+a],p[mode+'_'+b])
    return result

def train():
    rep=load('runs/v052_fit/summary.json')
    assert rep['config']['cache_metadata_sha256']==sha('cache/v052_sim/metadata.json')
    assert len(rep['metrics'])==17
    out=[]
    for g in ('T0','T1','T2','T3','T4','BC0','BC'):
        items=[]
        for k,v in rep['metrics'].items():
            if v['group']!=g:continue
            assert v['sha256']==sha('weights/v052_fit/'+k+'.pt')
            assert v['variance_rows_frozen'] and v['other_modules_frozen']
            assert v['steps']==(0 if g in ('T0','BC0') else 640)
            s=v['deployment_precision']['sim']['metrics']
            r=v['deployment_precision']['real']['metrics']
            items.append(dict(model=g,seed=v['seed'],sim=s['macro_mae'],real=r['macro_mae'],
                sim_xyz=s['by_stage']['pick']['active_xyz5_mm'],
                sim_close=s['by_stage']['grasp']['active_jaw_mae'],
                sim_swap=s['red_green']['active_xyz5_change_mm'],
                sim_retry=s['by_stage']['retry']['norm_mae'],real_xyz=r['by_stage']['pick']['active_xyz5_mm']))
        assert len(items)==(1 if g in ('T0','BC0') else 3)
        out.extend(items)
    table('training',out)
    return {g:{k:float(np.mean([r[k] for r in out if r['model']==g]))
            for k in out[0] if k not in ('model','seed')} for g in ('T0','T1','T2','T3','T4','BC0','BC')}

def seal():
    items=[]
    for run in ['v051_bound_old']+['v051_resume_'+k for k in HEADS if k!='old']+[
            j['name'] for j in load('logs/v051_probe_plan.json')['jobs']]+[
            j['name'] for j in load('logs/v051_probe_start.json')['survey']]:
        root=Path('runs')/run
        for key in ('trace.jsonl','config.json','initial.json','centers.npy','brick_xyz.npy','results.json'):
            items.append(root/key)
        if (root/'measured.npy').exists():items.append(root/'measured.npy')
    for pat in ['weights/v052_fit/*.pt','weights/v050_skill/*.pt','src/*5[12].py','src/*5[12].sh',
                'runs/v051_report/*.json','runs/v051_report/*.csv','runs/v052_fit/*.json','runs/v051_check/check.json',
                'cache/v052_sim/*','runs/v051_shadow/*.json','runs/v052_shadow/*.json',
                'logs/v051*plan.json','logs/v051_probe_start.json','logs/v051_probe_trained.json']:
        items.extend(Path('.').glob(pat))
    items=[p for p in items if p.name!='files.json']
    target=Path('logs/v051_v052_evidence.sha256')
    with target.open('w') as f:
        for path in sorted(set(items)):
            print(sha(path),path,sep='  ',file=f)
    print('SEALED',len(items),target)
if __name__=='__main__':
    save('effects.json',dict(bounded=full(),designated=compare(),offline=train()))
    seal()
