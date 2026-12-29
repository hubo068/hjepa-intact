"""Audit the pickup-to-transfer handoff and the shared retreat envelope.

Run after report58.py. Hand and command drops are measured against their own
running maximum in the final 45 pickup controls. A low hand is not in itself
a slip. This program reads simulator truth only after all trials have ended.
"""
from collections import defaultdict,Counter
from pathlib import Path
import csv,json,sys
import numpy as np
from score58 import D,read,first,_tcp,gap,xyz
from report58 import save_table,pair

def drop(z):return first(np.maximum.accumulate(z)-z>=10.)

def detail(r,cfg,z,available):
    i=int(r['slot'])
    off=json.loads(r['anchors'])[2]*5
    start=370-56*5+off
    t=slice(start,start+45)
    arm=z['arm'][t,i,7:]
    hand=_tcp(arm)*1000
    given=_tcp(z['commands'][t,i,7:])*1000
    brick=xyz(z['objects'][:,i,cfg['objects'].index('green_brick')],.02)*1000
    distance=gap(hand,brick[t])
    zh=hand[:,2];zc=given[:,2]
    j3,j4=z['joints'][t,i,5],z['joints'][t,i,7]
    req3,req4=z['joint_target'][t,i,5],z['joint_target'][t,i,7]
    assert cfg['joint'][7]=='right_arm_joint4'
    j3step=first(j3<-2.782)
    beyond=first(req3<-2.812)
    a,b=drop(zh),drop(zc)
    z=brick[t,2]-brick[19,2]
    peak=int(np.argmax(z))
    after=np.flatnonzero(z[peak+1:]<20) if z[peak]>=20 else []
    low=peak+1+int(after[0]) if len(after) else None
    return dict(group=r['group'],seed=int(r['seed']),has_target=available,start_step=start+1,
        hand_10mm=a,cmd_10mm=b,hand_before=bool(a and b and a<b),
        hand_max_drop_mm=float(max(np.maximum.accumulate(zh)-zh)),
        cmd_max_drop_mm=float(max(np.maximum.accumulate(zc)-zc)),
        near_at_hand_drop=bool(a and distance[a-1]<40),
        high_gap_mm=float(distance.max()),j3_at_or_before=bool(a and j3step and j3step<=a),
        requested_beyond_before=bool(a and beyond and beyond<=a),
        j3_near=j3step,j4_near=first(j4>1.561),j3_beyond=beyond,j4_beyond=first(req4>1.591),
        peak_z_mm=float(z[peak]),peak_step=start+peak+1,peak_gap_mm=float(distance[peak]),
        below_step=start+low+1 if low is not None else None,
        below_z_mm=float(z[low]) if low is not None else None,
        below_gap_mm=float(distance[low]) if low is not None else None,
        hand_change_mm=float(zh[low]-zh[peak]) if low is not None else None,
        low_z_mm=float(brick[start+30:start+45,2].min()-brick[19,2]))

def rows(root,key):
    with (root/(key+'.csv')).open(newline='') as f:return list(csv.DictReader(f))

def main(root):
    doc=read(root/'summary.json')
    entries=rows(root,'episodes')
    parts=rows(root,'pieces')
    targets={(r['group'],r['seed']) for r in parts if r['color']=='green' and r['target']=='True'}
    by_run=defaultdict(list)
    for r in entries:by_run[r['run']].append(r)
    orig={};out=[];timeline=defaultdict(Counter)
    for name,items in by_run.items():
        d=D/name
        cfg=read(d/'config.json')
        with np.load(d/'state.npz') as data:
            z={k:data[k] for k in ['arm','objects','commands','joints','joint_target']}
        tags={int(r['slot']):r['group'] for r in items}
        assert len(tags)==10
        for r in items:
            key=(r['group'],r['seed'])
            orig[key]=z['objects'][20,int(r['slot']),:,:3]
            out.append(detail(r,cfg,z,key in targets))
        with (d/'trace.jsonl').open() as stream:
            for line in stream:
                r=json.loads(line)
                n=sum('separation' in e for e in r['safe'])
                if n:
                    labels=' + '.join(a['stage'] for a in r['meta']['active'])
                    timeline[tags[r['i']]][labels]+=n
    groups=doc['groups']
    extra={}
    for key,stats in groups.items():
        assert sum(timeline[key].values())==stats['sep_steps']
        m=[r for r in out if r['has_target'] and r['group']==key]
        assert len(m)==stats['green']['target']
        totals={k:sum(bool(r[k]) for r in m) for k in
            'hand_10mm cmd_10mm hand_before near_at_hand_drop j3_at_or_before requested_beyond_before j3_near j4_near j3_beyond j4_beyond'.split()}
        extra[key]=dict(**totals,separation_phases=timeline[key])
    scores={(e['group'],e['seed']):int(e['passed']=='True') for e in entries}
    aligned={}
    for tag in doc['engineering']['passed']:
        a,b=tag.split('-')
        ok=[k for g,k in scores if g==a and 1000*max(gap(orig[a,k],orig[b,k]))<=1.]
        aligned[tag]=pair({k:scores[a,k] for k in ok},{k:scores[b,k] for k in ok}) if ok else None
    manual=[r for r in rows(root,'layers') if r['group']=='Base' and r['c']=='green' and int(r['u'])>=18 and float(r['down_mm'])<=-10]
    for r in manual:
        f=lambda name:float(r[name+'_mm'])
        assert abs(sum(f(k) for k in ['inherited','residual','edge','correction','projection'])-f('down'))<1.e-3
    save_table(root/'transition.csv',out)
    if manual:save_table(root/'falling.csv',manual)
    with (root/'transition.json').open('x') as f:
        json.dump(dict(groups=extra,engineering_aligned=aligned),f,indent=2,allow_nan=False)
    print(root.name,len(out),'green transitions',len(manual),'base falling packets')

if __name__=='__main__':main(Path(sys.argv[1]))
