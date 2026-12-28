"""Secondary matched challenge. Deliberately weak closure; no artificial release."""
from audit55 import inspect_job, summarize, compare, write_scores, verifier, CLASSES, ACTIONS
from audit53 import settled,holm
from collections import defaultdict,Counter
import verifier54
import recovery55
from pathlib import Path
from stress55 import read, digest
from study51 import save
import json,numpy as np
from audit54 import save_rows
from challenge55 import PLAN

OUT=Path('runs/v53c_report')
def main():
    plan=read(PLAN)
    main=read('logs/v53b_plan.json')
    assert plan['root']==digest('logs/v53b_plan.json')
    assert main['split']['test'][:10]==plan['ids']
    ids=plan['ids']
    groups=['Joint','Obs','Fixed','Standard']
    old=read(verifier54.WEIGHTS)
    rows=[];attempts=[]
    paired=defaultdict(list)
    controls={}
    variants={}
    same=[]
    for j in plan['jobs']:
        sd=j['sd'];g=j['label']
        assert j['seeds']==ids and j['grip']==[2.29]*10 and j['A'] in (7,10)
        folder=Path('weights/v53b_standard' if g=='Standard' else 'weights/v53b')
        v=folder/'adapted.json'
        m=folder/(('Obs' if g=='Obs' else 'Joint')+f'_{sd}.json')
        root=Path('runs')/j['name']
        cfg=read(root/'config.json')
        assert cfg['weights']==digest(f'weights/v053/Full_{sd}.pt')
        assert digest(v)==cfg['verifier'] and (cfg['recovery']==(None if g=='Fixed' else digest(m)))
        vf=read(v);net=read(m) if g!='Fixed' else None
        for r,a,pos in inspect_job(j,Path('.'),old,main['split']['train'],vf,net):
            rows.append(r);attempts.extend(a);paired[r['seed']].append(pos)
        last=4+j['A']+26
        slot=[[] for _ in ids]
        for x in map(json.loads,(root/'trace.jsonl').open()):
            q=x['q']
            if q<last:
                slot[x['i']].extend(x['sent'])
                if q>=4+j['A']+4:assert x['grip_floor']==2.29
            else:assert 'grip_floor' not in x
        for i,s in enumerate(ids):
            sent=np.asarray(slot[i])
            np.testing.assert_allclose(sent[5*(4+j['A']+6):,13],2.29,atol=1.e-6)
        if g=='Joint':
            w=read('weights/v53b_standard/adapted.json')
            st=read(f'weights/v53b_standard/Joint_{sd}.json')
            ob=read(f'weights/v53b/Obs_{sd}.json')
            import verifier55
            for x in read(root/'results.json'):
                a=x['attempts'][0]
                norm=verifier55.predict(w,a['frames'])
                obs=recovery55.predict(ob,a['prob'],a['frames'],x['hidden'])
                standard=recovery55.predict(st,norm,a['frames'],x['hidden'])
                same.append(dict(seed=x['seed'],sd=sd,A=j['A'],truth=a['truth'],
                    Joint=x['action'],Obs=max(obs,key=obs.get),Standard=max(standard,key=standard.get),
                    Fixed='accept' if a['pred']=='held' else 'relocate'))
    poses=settled(paired)
    index={(r['seed'],r['A'],r['sd'],r['label']):r for r in rows}
    assert len(index)==len(rows)==160 and len(same)==40
    for s in ids:
        assert len({(r['color'],r['slot']) for r in rows if r['seed']==s})==1
    boot=np.random.default_rng(552901).integers(len(ids),size=(20000,len(ids)))
    for k in ['final','carry','first_strict','missed_retry','false_retry','rescued']:
        def col(g):return np.asarray([[index[s,a,sd,g][k] for a in (7,10) for sd in (601,602)] for s in ids])
        for g in groups[1:]:
            x,y=col('Joint'),col(g)
            r=compare(x,y,boot)
            r.update(gain=int((x>y).sum()),loss=int((x<y).sum()))
            controls.setdefault('Joint-'+g,{})[k]=r
    for key,p in holm({q:r['final']['p_exact'] for q,r in controls.items()}).items():
        controls[key]['final']['p_holm']=p
    def ver(k):
        return {g:{ix:verifier([dict(a,pred=a[k]) for a in attempts if a['label']==g and a['attempt']==ix]) for ix in (1,2)} for g in groups}
    dec={}
    for g in groups:
        c=Counter((r['first_truth'],r['action']) for r in rows if r['label']==g)
        dec[g]={t:{a:c[t,a] for a in ACTIONS} for t in CLASSES}
    report=dict(rows=rows,attempts=attempts,n=len(rows),ids=ids,settled=poses,n_matched=sum(p['matched'] for p in poses),
       summary={g:summarize([r for r in rows if r['label']==g]) for g in groups},effects=controls,
       verifier=ver('pred'),old_verifier=ver('old_pred'),decisions=dec,matched_actions=same,
       plan_sha256=digest(PLAN),primary=False,protocol='Additional weak closure setting 2.29. No position intervention. Augmented and unaugmented differ in both observer and policy. Do not pool with main evaluation.')
    for field in ['A','sd']:
        report['by_'+field]={z:{g:summarize([r for r in rows if r['label']==g and r[field]==z])
                  for g in groups} for z in sorted(set(r[field] for r in rows))}
    write_scores(OUT,report)
    save_rows(OUT/'same_decisions.csv',same)
    print('CHALLENGE VERIFIED',report['n_matched'],[(g,r['first_strict'],r['final'],r['first_drop'],r['search']) for g,r in report['summary'].items()])
if __name__=='__main__':main()
