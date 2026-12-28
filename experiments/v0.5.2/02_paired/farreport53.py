"""Audit the pre-registered far challenge, keeping the failure-discovery panel separate."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from audit53 import load,audit,paired,holm,score_job,prepare_groups,settled,response,summarize,csv_table
from score51 import _tcp
from study51 import digest
from space53 import tools
OUT=Path('runs/v052far_report')
def check(j,weights):
    d=Path('runs')/j['name']
    cfg=load(d/'config.json')
    g=j['label']
    assert cfg['weights']==weights[('Full' if g=='Hold' else g)+'_601']
    a=np.load(d/'measured.npy')
    pts=np.load(d/'centers.npy')
    logs=defaultdict(list)
    for r in map(json.loads,(d/'trace.jsonl').open()):logs[r['i']].append(r)
    for r,pose in score_job(j):
        i,c=r['i'],r['color']
        xx=a[:,i,7:]
        p=pts[:,i,c]
        h=_tcp(xx)
        gap=np.linalg.norm(p-h,axis=1)*1000
        dz=(p[:,2]-p[19,2])*1000
        seq=logs[i]
        cmd=np.array([v['sent'] for v in seq]).reshape(-1,14)[:,7:]
        continuous=bool(r['success'] and (gap[-25:]<=40.00001).all() and (dz[-25:]>=19.99999).all())
        held140=bool(r['success'] and gap[-1]<=40.00001 and dz[-1]>=19.99999)
        issued=np.array([v['q'] for v in seq if v.get('pinned',False)])
        if len(issued):
            assert g=='Hold' and np.array_equal(issued,np.arange(23,28))
            for v in seq[23:]:
                assert np.max(abs(np.array(v['requested'])[:,7:13]-xx[114,:6]))<1e-5
                assert np.max(abs(np.array(v['requested'])[:,13]-cmd[114,6]))<1e-6
        for v in seq[4:]:
            if 'requested' in v and not v.get('pinned',False):
                assert np.array_equal(v['requested'],v['pre_guard'])
        r.update(continuous=continuous,held140=held140,pinned=bool(len(issued)),
             step115=float(dz[114]),step140=float(dz[-1]),tail_low=float(dz[-25:].min()),
             drift_mm=float(np.linalg.norm(h[-25:]-h[114],axis=1).max()*1000),
             command_mm=float(np.linalg.norm(_tcp(cmd)[-25:]-h[114],axis=1).max()*1000),
             before115=float(dz[:115].max()),radius_mm=float(np.linalg.norm(p[19,:2]+[.32165,.52518])*1000))
        yield r,pose
def panel(jobs,name,weights):
    rows=[]
    starts=defaultdict(list)
    for j in jobs:
        for r,pose in check(j,weights):
            rows.append(r)
            starts[r['seed']].append(pose)
    ids,groups=prepare_groups(rows)
    assert len(ids)==20
    starts=settled(starts)
    summary={}
    for g,tab in groups.items():
        items=list(tab.values())
        summary[g]=summarize(items,[response(g,s,tab[s,0],tab[s,2]) for s in ids])
        summary[g].update(**{k:sum(bool(q[k]) for q in items) for k in ('continuous','held140','pinned')})
        print(name,g,*[summary[g][k] for k in ('wins','both','wrong','at80','early','final','continuous','held140','pinned')])
    def comp(a,b,k):return paired(*({key:v[k] for key,v in groups[m].items()} for m in (a,b)))
    effects={}
    for a,b in [('Full','BC'),('Hold','Full'),('Full','Head'),('Full','Random')]:
        if a not in groups or b not in groups:continue
        effects[a+'-'+b]={k:comp(a,b,k) for k in ('success','final','continuous','held140')}
    if name=='challenge':
        primary={'Full-BC':effects['Full-BC']['success'],'Hold-Full':effects['Hold-Full']['final']}
        pv=holm({k:r['p_flip'] for k,r in primary.items()})
        for k,r in primary.items():r['holm_far']=pv[k]
    data=dict(summary=summary,effects=effects,starts=starts,n_matched=sum(x['matched'] for x in starts))
    csv_table(OUT/(name+'.csv'),rows)
    print('MATCH',name,data['n_matched'])
    return data

def main():
    plan=load('logs/v052far_plan.json')
    start=load('logs/v052far_start.json')
    prior=load('logs/v052p_plan.json')
    assert set(plan['split']['test']).isdisjoint(sum(prior['split'].values(),[]))
    for k,h in start['code'].items():assert digest('src/'+k)==h
    for k,h in start['weights'].items():assert digest('weights/v052p/'+k+'.pt')==h
    OUT.mkdir(exist_ok=True)
    challenge=panel(plan['jobs'],'challenge',start['weights'])
    rerun=panel(start['repeat']+[j for j in prior['jobs'] if j['label']=='Full'],'regression',start['weights'])
    (OUT/'results.json').write_text(json.dumps(dict(challenge=challenge,regression=rerun),indent=1,allow_nan=False))
if __name__=='__main__':main()
