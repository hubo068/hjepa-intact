"""Rescore the same archived observations under BOTH recovery heads.

No intervention in the simulator. For the two conditions without actor-based
recovery the missing 5 features are recomputed here, never used online.
"""
from collections import Counter,defaultdict
from pathlib import Path
import base64,csv,json
import cv2,numpy as np
from lane50 import JOBS,check,OUT,complete,SAMPLE
from audit50 import heads,COLORS
from learn45 import label
from context50 import Memory,physical_inputs,vector
from contact45 import strong_contact
from worker45 import actor,predict,decode
from worker50 import actions
from detail45 import confusion

def replay(job,live,models):
    d=Path('runs',job['name'])
    prev={}
    mem=defaultdict(Memory)
    assert complete(d.name)
    for row in map(json.loads,(d/'trace.jsonl').open()):
        i,q=row['i'],row['q']
        m=mem[i]
        m.observe(q,row['obs'],row['det'],row['wrist'],prev.get(i))
        prev[i]=row['sent'][-1]
        for e in row['events']:
            if e['kind']!='decision':continue
            c=COLORS.index(e['color'])
            a=e['arm']
            ctx=m.context(a,c,e['phase'])
            images=decode([base64.b64encode((d/f'{i}_{q:03}_{cam}.jpg').read_bytes()).decode('ascii') for cam in range(3)])
            base=physical_inputs(images,ctx)
            np.testing.assert_allclose(base,e['base'],atol=1e-7,rtol=0.)
            values=actions(live,images,ctx)
            diff=None
            if e['actors'] is not None:
                diff=float(np.max(np.abs(np.asarray(e['actors'])-values)))
            score={k:predict(models[k],vector(k,base,values))['prob'] for k in ('noactor','task')}
            flag=strong_contact(ctx['gap'],e['rule'])
            truth=label(dict(row,arm=a))[0]
            actual=e['source']
            if actual=='noactor':assert abs(score[actual]-e['prob'])<1e-6
            # Always use the actual logged probability when it is available.
            error=abs(score[actual]-e['prob'])
            discord=(score[actual]>=.5)!=e['recover']
            score[actual]=e['prob']
            x,y=score['noactor']>=.5,score['task']>=.5
            assert e['stop']==(score[actual]>=.5 and not flag)
            yield dict(seed=job['seeds'][i],method=job['method'],step=q*5,color=c,arm=a,phase=e['phase'],unloaded=truth,
                       p36=score['noactor'],p41=score['task'],guard=int(flag),stop36=int(x and not flag),
                       stop41=int(y and not flag),raw_changed=int(x!=y),effective_changed=int((x!=y) and not flag),
                       replay_error=error,actor_error=diff,replay_disagreement=int(discord))

def stats(rows):
    f=[r for r in rows if r['effective_changed']]
    return dict(n=len(rows),unloaded=sum(x['unloaded'] for x in rows),
               raw_changed=sum(x['raw_changed'] for x in rows),
               stop_changed=len(f),better=sum(x['stop41']==x['unloaded'] for x in f),
               worse=sum(x['stop41']!=x['unloaded'] for x in f),
               changed_seeds=sorted(set(x['seed'] for x in f)),
               confusion={key:confusion([(bool(x['unloaded']),bool(x[key])) for x in rows])
                          for key in ('stop36','stop41')})

def export(rows,actual,seeds,statsfile,stem):
    result={}
    assert len(set(seeds))==100
    rows=[x for x in rows if x['seed'] in seeds]
    counts=json.loads((OUT/statsfile).read_text())['methods']
    for k in counts:
        items=[r for r in rows if r['method']==k]
        result[k]=stats(items)
        assert result[k]['confusion']['stop41' if k in ('full','headonly') else 'stop36']==counts[k]['summaries']['decisions']['stop']
    result['all']=stats(rows)
    result['validation']=dict(n_actor=sum(x['actor_error'] is not None for x in rows),
            max_actor_diff=max(x['actor_error'] or 0 for x in rows),
            max_p_diff=max(x['replay_error'] for x in rows),
            decision_mismatches=sum(x['replay_disagreement'] for x in rows))
    result['contrasts']={}
    for a,b in [('noactor','headonly'),('masked','full')]:
        discord={s for s in seeds if actual[s,a]!=actual[s,b]}
        changed=set(result[a]['changed_seeds'])|set(result[b]['changed_seeds'])
        result['contrasts'][a+'__'+b]=dict(discordant=sorted(discord),changed=sorted(changed),
                changed_and_discordant=sorted(changed&discord),discordant_without_switch=sorted(discord-changed))
    with (OUT/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/(stem+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(stem,result['all'],result['validation'],result['contrasts'])

def main():
    from matched50 import plan
    jobs,items,matched=plan()
    cv2.setNumThreads(1)
    models=heads()
    live=actor()
    rows=[]
    actual={}
    for job in jobs:
        batch=list(replay(job,live,models))
        rows.extend(batch)
        d=Path('runs',job['name'])
        for j in json.loads((d/'results.json').read_text()):actual[j['seed'],j['variant']]=j['success']
        print(d.name,len(batch),len(rows),flush=True)
    assert len(actual)==4*len(items)
    export(rows,actual,SAMPLE,'factorial.json','replay')
    export(rows,actual,matched,'settled100.json','replay_settled')

if __name__=='__main__':main()
