"""Offline audit only. Task strings are unavailable to the event detector."""
from collections import Counter
import hashlib
from scipy.spatial.transform import Rotation
from replay57 import *
from replay57_extract import columns,digest

def evaluate_buttons():
    task=TASKS[1]
    # Prior to this step, predictions for both partitions have been committed.
    path=OUT/'button_predictions.json'
    rows=load(path)['rows']
    assert {(r['episode'],r['part']) for r in rows}=={
           (i,k) for k in ('dev','val') for i in split()[task][k]}
    labels={}
    for line in read(ROOT/task/'meta/tasks.jsonl').splitlines():
        r=json.loads(line)
        labels[r['task_index']]=[x.strip() for x in r['task'].split(':')[1].split(',')]
    for r in rows:
        episode=r['episode']
        x=pq.read_table(files(task,episode)[0],columns=['task_index'],use_threads=False)['task_index'].to_numpy()
        assert len(set(x))==1
        y=labels[int(x[0])]
        r['reference']=y
        r['instruction_match']=r['sequence']==y
        r['align']=sum(p==t for p,t in zip(r['sequence'],y))
        r['pressed']=' '.join(r['sequence'])
        r['goal']=' '.join(y)
        r['triggers']=len(r['events'])
        r['events_n']=len(r['sequence'])
        r['frames']=' '.join(str(e['frame']) for e in r['events'] if e['new'])
    mark={}
    for part in ('dev','val'):
        methods={}
        for method in sorted({r['method'] for r in rows}):
            samples=[r for r in rows if r['part']==part and r['method']==method]
            assert len(samples)==len(set(r['episode'] for r in samples))
            methods[method]=dict(n=len(samples),matches=sum(r['instruction_match'] for r in samples),
                 aligned=sum(r['align'] for r in samples),exact_count=sum(r['events_n']==3 for r in samples),
                 raw_triggers=sum(r['triggers'] for r in samples),collapsed=sum(r['events_n'] for r in samples),
                 observed_order_zero_errors=[r['episode'] for r in samples if r['instruction_match']],
                 prefix_checks=sum(r['prefix_checks'] for r in samples))
        mark[part]=methods
    samples=[r for r in rows if r['part']=='val' and r['method']=='fused']
    targets=[r['reference'] for r in samples]
    guesses=[[p['color'] for p in r['next_guesses']] for r in samples]
    mark['forecast']=dict(n=len(samples),correct=[sum(len(p)>k and p[k]==t[k] for p,t in zip(guesses,targets)) for k in range(3)],
       all_three=sum(p==t for p,t in zip(guesses,targets)),time0=Counter(p[0] for p in guesses),
       reference=Counter(' '.join(t) for t in targets))
    mark['source']={'predictions_sha256':digest(path),'detector_sha256':digest(Path(__file__).with_name('replay57_button.py'))}
    simple=[{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in rows]
    columns(simple,OUT/'button_scores.csv')
    save(OUT/'button_scores.json',mark)
    print(json.dumps(mark['val'],ensure_ascii=False),mark['forecast'])

def audit_actions():
    rows=[]
    for task,sp in split().items():
        for part in ('dev','val'):
            for i in sp[part]:
                s,a,t=data(task,i)
                assert np.array_equal(a[:-1],s[1:])
                assert np.array_equal(s[:,[6,13]],s[:,[20,27]])
                assert np.array_equal(a[:,[6,13]],a[:,[20,27]])
                ee=s[:,:14].reshape(-1,2,7).astype(float)
                p=np.diff(ee[:,:,:3],axis=0)
                velocity=np.linalg.norm(p.reshape(-1,6),axis=1)
                r=Rotation.from_euler('xyz',ee[:,:,3:6].reshape(-1,3))
                dr=(r[2:]*r[:-2].inv()).magnitude()
                j=np.diff(s[:,14:].reshape(-1,2,7)[:,:,:6],axis=0)
                speed=np.linalg.norm(j.reshape(-1,12),axis=1)
                k=int(np.max(np.abs(j),axis=(1,2)).argmax())
                # Diagnostic lag alone. No shifting trajectories before scoring.
                corr=[np.corrcoef(velocity[15:-15],np.minimum(speed[15+q:len(speed)-15+q],.25))[0,1] for q in range(-15,16)]
                rows.append(dict(task=task,part=part,episode=i,n=len(s),ee_mm_max=float(1000*np.linalg.norm(p,axis=2).max()),
                    orient_rad_max=float(dr.max()),jaw_step_max=float(np.abs(np.diff(ee[:,:,6],axis=0)).max()),
                    joint_jump_max=float(np.abs(j).max()),jump_at=k,steps_to_end=len(s)-k-1,
                    ee_both_mm_at_jump=float(velocity[k]*1000),corr0=float(corr[15]),
                    corr_best=float(max(corr)),joint_lag_steps=int(np.argmax(corr)-15)))
    columns(rows,OUT/'actions.csv')
    stats={}
    for task in TASKS:
        z=[r for r in rows if r['task']==task]
        stats[task]={'n':len(z),'over04':sum(r['joint_jump_max']>.4 for r in z),
           'min_median_max':{k:np.percentile([r[k] for r in z],[0,50,100]).tolist() for k in rows[0] if k not in ('task','part','episode')}}
    save(OUT/'actions.json',stats)
    print(stats)
if __name__=='__main__':
    evaluate_buttons()
    audit_actions()
