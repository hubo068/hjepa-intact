"""Read-only analysis of paired branches. Use --partial during collection.
All rows use one-based physical steps, contact channels never enter control.
"""
import argparse, csv, json
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from scipy.spatial.transform import Rotation
from forkaudit58 import load, sha, read, center, tcp, norm, scalar

FOCUS=(46914659,46447648)
SOURCE=Path('runs/v054s2_g2_05_sort')
OUT=Path('runs/v054c_slip_report')


def first(mask,offset=351):
    where=np.flatnonzero(mask)
    return int(offset+where[0]) if len(where) else None


def force(d,i,cfg):
    if 'forces' not in d:return None
    ids=[cfg['bodies'].index('right_arm_gripper_'+name+'_link') for name in ('left','right')]
    return np.linalg.norm(d['forces'][:,i][:,ids],axis=-1)


def alignment(ori,pre,g,i):
    start=350-len(pre['arm'])
    a,b=ori['objects'][start:350,i,g],pre['objects'][:,i,g]
    delta=norm(center(a)-center(b))
    hand=norm(tcp(ori['arm'][start:350,i,7:])-tcp(pre['arm'][:,i,7:]))
    diff=np.abs(ori['joints'][start:350,i]-pre['joints'][:,i])
    angle=np.rad2deg((Rotation.from_quat(a[:,3:7])*Rotation.from_quat(b[:,3:7]).inv()).magnitude())
    right=np.abs(ori['joints'][349,i,1:12:2]-pre['joints'][-1,i,1:12:2]).max()
    return dict(start=start,green350_mm=delta[-1],hand350_mm=hand[-1],joints350_max=diff[-1].max(),
                right_joint350_max_rad=right,
                green350_deg=angle[-1],green_max_mm=delta.max(),hand_max_mm=hand.max(),
                match=max(delta[-1],hand[-1])<=1.)


def describe(d,i,cfg,key,z0,time):
    seed=cfg['seeds'][i]
    green=cfg['objects'].index('green_brick')
    hand=d['arm'][:,i,7:]
    cmd=d['cmd'][:,i,7:]
    tip=tcp(hand)
    command=tcp(cmd)
    raw=d['objects'][:,i,green]
    block=center(raw)
    gap=norm(tip-block)
    slide=(block[:,2]-z0)*1000
    lift=(tip[:,2]-z0)*1000
    active=cfg['starts'][i][2]==56
    held=(slide>=20)&(gap<40)
    t=np.arange(351,351+len(gap))
    falls=(t>=370)&(gap>=40)&np.maximum.accumulate(held)
    f=force(d,i,cfg)
    both=(f>.1).all(1) if f is not None else None
    m=d['joints'][:,i]
    spread=1000*(m[:,-2]-m[:,-1])
    sig=(t>=371)&(t<=415)
    tail=(t>=401)&(t<=415)
    convey=t>=416
    record=dict(gpu=cfg['gpu'],key=key,slot=i,seed=seed,focus=seed in FOCUS,active=active,
                first_held=first(held),first_separated=first(falls),gap40_after_close=first((t>=370)&(gap>=40)),
                peak_mm=slide[sig].max(),
                end415_mm=slide[64],end415_gap_mm=gap[64],end445_mm=slide[-1],end445_gap_mm=gap[-1],
                last15=bool(held[tail].all()),carry30=bool(held[convey].all()),
                sustained=bool(held[tail|convey].all()),held_steps=int(held[tail|convey].sum()),
                min_height_mm=slide[tail|convey].min(),max_gap_mm=gap[tail|convey].max(),
                jaw_370=hand[19,6],jaw_390=hand[39,6],jaw_415=hand[64,6],
                spread_370_mm=spread[19],spread_390_mm=spread[39],spread_415_mm=spread[64],
                first_bilateral=first(both) if f is not None else None,
                strong_contacts_370=bool((f[19]>1.).all()) if f is not None else None,
                right_finger_min_370_N=f[19].min() if f is not None else None,
                right_finger_max_370_N=f[19].max() if f is not None else None,
                shift_370_block_mm=slide[19],gap370_mm=gap[19],
                last_bilateral=int(t[both][-1]) if f is not None and both.any() else None,
                bilateral_tail_steps=int(both[tail|convey].sum()) if f is not None else None,
                j3_margin=float(m[:,5].min()+2.792),j4_margin=float(1.571-m[:,7].max()),
                limited=int(d['flags'][:,i].sum()) if 'flags' in d else None)
    if seed in FOCUS:
        for j,s in enumerate(t):
            time.append(dict(gpu=cfg['gpu'],key=key,seed=seed,t=s,tip_mm=lift[j],block_mm=slide[j],
                             cmd_mm=(command[j,2]-z0)*1000,gap_mm=gap[j],jaw_cmd=cmd[j,6],
                             jaw_actual=hand[j,6],spread_mm=spread[j],vx=raw[j,7],vy=raw[j,8],vz=raw[j,9],
                             finger_left_N=f[j,0] if f is not None else None,
                             finger_right_N=f[j,1] if f is not None else None,
                             j3=m[j,5],j4=m[j,7],held=held[j]))
    return record,block,tip


def summarize(rows):
    active=[r for r in rows if r['active']]
    return dict(n=len(active),last15=sum(r['last15'] for r in active),
                all45=sum(r['sustained'] for r in active),failures=[r['seed'] for r in active if not r['sustained']],
                focus=[{k:r[k] for k in ('seed','sustained','last15','first_separated','last_bilateral',
                     'end415_mm','end445_mm','max_gap_mm','limited')} for r in active if r['focus']])


def pairs(rows):
    bykey={k:{r['seed'] for r in rows if r['key']==k and r['active'] and r['sustained']}
           for k in sorted(set(r['key'] for r in rows))}
    return {k:dict(vs_issued_gains=sorted(x-bykey['issued']),vs_issued_losses=sorted(bykey['issued']-x),
                   vs_repeat_gains=sorted(x-bykey['repeat']),vs_repeat_losses=sorted(bykey['repeat']-x),
                   gains_against_both=sorted(x-bykey['issued']-bykey['repeat']),
                   losses_against_both=sorted((bykey['issued']&bykey['repeat'])-x))
            for k,x in bykey.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    p.add_argument('--tag',default='b')
    p.add_argument('--tag1',default='c')
    args=p.parse_args()
    assert all(tag.replace('_','').isalnum() for tag in (args.tag,args.tag1))
    old=load(SOURCE/'state.npz')
    spec=read(SOURCE/'config.json')
    prior={k:old[k][350:445] for k in ('arm','objects','joints')}
    prior['cmd']=old['commands'][350:445]
    c=spec['objects'].index('green_brick')
    z0=center(old['objects'][19,:,c])[:,2]
    hist=dict(seeds=spec['job']['seeds'],gpu=-1,objects=spec['objects'],starts=read(SOURCE/'starts.json'))
    timeline,rows,delta=[],[],[]
    ref=[describe(prior,i,hist,'history',z0[i],timeline) for i in range(10)]
    stats=dict(history=summarize([r[0] for r in ref]))
    if not args.partial:
        import slipruns300_59,slipruns59
    errors,files,engines={},{},{}
    for gpu in (0,1):
        d=Path(f'runs/v054c_slip_g{gpu}_{args.tag1 if gpu else args.tag}')
        if args.partial and not (d/'fork.npz').exists():continue
        assert args.partial or (d/'finished').exists()
        cfg=read(d/'config.json')
        engines[d.name]=dict(start=cfg.get('start',300),code_sha=cfg['code_sha'])
        if not args.partial:
            program=slipruns59 if gpu else slipruns300_59
            assert sha(Path(program.__file__))==cfg['code_sha']
            assert cfg['branches']==program.BRANCHES[gpu] and len(cfg['branches'])==6
        assert cfg['seeds']==hist['seeds'] and cfg['starts']==hist['starts'] and cfg['stop']==445
        assert cfg['history_sha']==sha(SOURCE/'state.npz')
        try:
            before,snap=load(d/'before.npz'),load(d/'fork.npz')
        except BadZipFile:
            if args.partial:continue
            raise
        assert not before['done'].any() and np.all(snap['episode']==350)
        np.testing.assert_allclose(before['joints'][-1],snap['articulation.robot.joint_position'],atol=1e-6)
        for i,s in enumerate(cfg['seeds']):
            delta.append(dict(gpu=gpu,slot=i,seed=s,**alignment(old,before,c,i)))
        issued={}
        for k in cfg['branches']:
            path=d/(k+'_roll.npz')
            if args.partial and not path.exists():continue
            try:
                r=load(path);start=load(d/(k+'.npz'))
            except BadZipFile:
                if args.partial:continue
                raise
            assert r['cmd'].shape==(95,10,14) and not r['done'].any()
            assert snap.keys()==start.keys() and all(np.isfinite(v).all() for v in r.values())
            err=max(float(np.abs(v-start[n]).max()) for n,v in snap.items())
            assert err<=1.e-4
            errors[d.name+'/'+k]=err
            if k in ('issued','repeat'):np.testing.assert_array_equal(r['cmd'],prior['cmd'])
            if not args.partial:
                cmd,flags=program.change(k,old['commands'],cfg['starts'])
                np.testing.assert_allclose(cmd,r['cmd'],rtol=0.,atol=1.e-6)
                np.testing.assert_array_equal(flags,r['flags'])
            one=[]
            for i in range(10):
                rec,b,h=describe(r,i,cfg,k,z0[i],timeline)
                if k=='issued':issued[i]=(b,h)
                delta_i=next(x for x in delta if x['gpu']==gpu and x['slot']==i)
                if not rec['active']:np.testing.assert_array_equal(r['cmd'][:,i],prior['cmd'][:,i])
                rot=Rotation.from_euler('xyz',r['cmd'][:,i,10:13])
                base=Rotation.from_euler('xyz',prior['cmd'][:,i,10:13])
                rec.update(versus_issued_block_mm=norm(b-issued[i][0]).max(),versus_issued_hand_mm=norm(h-issued[i][1]).max(),
                           versus_history_block_mm=norm(b-ref[i][1]).max(),versus_history_hand_mm=norm(h-ref[i][2]).max(),
                           matched350=delta_i['match'],max_angle_change_deg=np.rad2deg((rot*base.inv()).magnitude()).max(),
                           max_jaw_change_rad=abs(r['cmd'][:,i,13]-prior['cmd'][:,i,13]).max(),
                           max_command_change_mm=norm(tcp(r['cmd'][:,i,7:])-tcp(prior['cmd'][:,i,7:])).max())
                one.append(rec)
            stats[str(gpu)+'_'+k]=summarize(one)
            rows.extend(one)
        if not args.partial:files[d.name]={f.name:sha(f) for f in sorted(d.glob('*.npz'))}
    for k,r in stats.items():
        print(k,r['last15'],r['all45'],r['failures'],[(x['seed'],x['first_separated'],x['last_bilateral'],
              round(x['end415_mm'],1),round(x['end445_mm'],1),x['limited']) for x in r['focus']])
    if args.partial:return
    assert len(rows)==120 and len(timeline)==2470
    result=dict(source=SOURCE.name,source_sha=sha(SOURCE/'state.npz'),snapshots=errors,files=files,engines=engines,
                scripts={k:sha(Path('src')/k) for k in ('slip59.py','launchslip59.sh','slipruns59.py','auditslip59.py',
                        'slipruns300_59.py','slip300_59.py')},
                historical_focus=[r[0] for r in ref if r[0]['focus']],
                same_gpu={str(gpu):pairs([r for r in rows if r['gpu']==gpu]) for gpu in (0,1)},
                matched350={f"{gpu}_{k}":summarize([r for r in rows if r['gpu']==gpu and r['key']==k and r['matched350']])
                            for gpu,k in sorted(set((r['gpu'],r['key']) for r in rows))},
                rules=dict(primary='401..445 each step: green centre >=20mm above historical step-20 centre and TCP gap <40mm.',
                  start='GPU0 reset t300 with zero velocities. GPU1 reset t345 using measured linear velocity, backward difference joint velocity and zero angular object velocity. Replay to 350. Paired within GPU only.',
                  active='All ten slots retained. Nine on common schedule. Slot 8 has later green lift, no intervention, excluded from rates.',
                  match='Both the green centre and right TCP within 1mm at step 350.',
                  contact='Each right finger net contact force >0.1N. No body pair filter, not proof of contact with green.',
                  branches='Using step numbers: motor 364..445 tight=1.53, steady=1.88, loose=2.06. Deep lowers by up to 3 mm, 351..390. Smooth 65 mm vertical cubic rise over 28 steps from 371, hold until 415. Still freezes step 355 angle after 355, square additionally zeroes roll and rounds yaw to 90-degree increments. Gentle combines still, smooth and motor 1.84.',
                  split='The historical layouts are known failures. All comparisons are exploratory and paired only within the same fork. No policy selection claim on a held-out test set.',
                  spread='Difference between opposing finger joint translations in mm, not calibrated free aperture.',
                  limit='Fixed open-loop request through 30 carry steps. No release, place, recovery or episode score.'),
                stats=stats,focus_alignment=[r for r in delta if r['seed'] in FOCUS])
    text=json.dumps(result,default=scalar,allow_nan=False,indent=2)
    OUT.mkdir(exist_ok=True)
    for k,table in (('alignment',delta),('branches',rows),('timeline',timeline)):
        with (OUT/(k+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=table[0])
            w.writeheader()
            for r in table:w.writerow({n:round(float(v),7) if isinstance(v,(float,np.floating)) else scalar(v) for n,v in r.items()})
    (OUT/'summary.json').write_text(text+'\n')

if __name__=='__main__':main()
