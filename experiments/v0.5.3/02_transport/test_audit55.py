"""Run with python -B -m unittest test_audit55. CPU-only synthetic fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from audit55 import (ACTIONS, CASES, CLASSES, COLORS, DEV, LABELS, PLAN, SEEDS, SPEEDS,
                     audit, compare, digest, effects, loss_metrics, measure, panel)
import verifier54
import verifier55


def fixture():
    # Hand starts over the red brick and lifts it for steps 41–80.
    centers = np.zeros((80, 3, 3))
    centers[:, :, 0] = [0., -.15, .18]
    centers[40:, 0, 2] = .06
    poses = np.zeros((80, 14))
    poses[:, 11] = np.pi/2
    poses[:, 9] = .154 + centers[:, 0, 2]
    poses[:, 13] = 1.8
    return poses, centers, poses.copy()


def requested_job(batch, ids, speed, label='Develop', sd=601):
    return dict(name=f'Job_{batch}_{label}_{sd}_{speed}', label=label, sd=sd, A=speed,
                split='dev' if label=='Develop' else 'test', seeds=ids, colors=[0]*10,
                cases=[CASES[i%len(CASES)] for i in range(10)], bias=[[0,0,0]]*10,
                deltas=[[0,0]]*10, packets=4+2*(speed+26)+14)


def make_dev_batch(base, job):
    folder = base/'runs'/job['name']
    folder.mkdir(parents=True)
    n = job['packets']*5
    h = np.zeros((n,10,14))
    h[:,:,11] = np.pi/2
    h[:,:,13] = 1.8
    c = np.zeros((n,10,3,3))
    c[:,:,:,0] = [0., -.15, .18]
    c[60:,:,0,0] = .080
    c[50:,:,0,2] = .060
    results = []
    L = job['A']+26
    for i, seed in enumerate(job['seeds']):
        action = ACTIONS[i%4]
        chunks = [(4,4+L)]
        if action != 'accept':
            if action == 'lift':
                chunks.append((4+L,4+L+10))
                c[5*(4+L)-25:5*(4+L),i,0,2] = 0.
            else:
                chunks.append((4+L+14,4+L+14+L))
                c[:5*chunks[1][0],i,0,:] = 0.
                if action=='search':
                    c[55:110,i,0,2] = .06
        h[:,i,7] = c[:,i,0,0]
        h[:,i,9] = c[:,i,0,2]+.154
        if action=='search':
            h[110:5*(4+L),i,9] = .214
        attempts = []
        for b,e in chunks:
            m = measure(h[:,i], c[:,i], 0, b, e)
            pred = m['proxy']
            frames = np.zeros((e-b+1,29))
            frames[-1,0] = CLASSES.index(pred)
            attempts.append(dict(start=b, end=e, frames=frames.tolist(),
                                 truth=pred, ok=m['strict'], pred=pred,
                                 prob={k:float(k==pred) for k in CLASSES}))
        results.append(dict(seed=seed, color=0, case=job['cases'][i], action=action, i=i,
                            attempts=attempts, policy=None, hidden=[0.]*1024))
    config = dict(job,weights=digest(base/'weights/v053/Full_601.pt'),
                  verifier=digest(base/verifier55.WEIGHTS), recovery=None,
                  norm_sha=digest(base/'artifacts/v01/norm.json'))
    init = {key+'_brick':[list(c[19,i,k]-[0,0,.02])+[0.,0.,0.,1.] for i in range(10)]
            for k,key in enumerate(COLORS)}
    for file, data in (('config',config),('results',results),('initial',init),('settled',init)):
        (folder/(file+'.json')).write_text(json.dumps(data),encoding='utf8')
    np.save(folder/'measured.npy', h)
    np.save(folder/'centers.npy', c)
    np.save(folder/'brick_xyz.npy', c-[0,0,.02])
    with (folder/'trace.jsonl').open('w',encoding='utf8') as f:
        for q in range(n//5):
            t = max(q*5-1,0)
            for i in range(10):
                att=results[i]['attempts']
                end=att[-1]['end']
                cmd=h[q*5:q*5+5,i] if q<end else np.tile(h[5*end-1,i],(5,1))
                row=dict(q=q,i=i,color=0,stage='finished' if q>end else 'back',sent=cmd.tolist())
                if q<=end:
                    row['obs']=h[t,i].tolist()
                for ix,a in enumerate(att):
                    if a['start']<=q<a['end'] and (ix==0 or results[i]['action']!='lift'):
                        u=q-a['start']
                        if a['end']-q>10:
                            row['input']=dict(u=u,A=job['A'],color=0,retry=ix)
                        else:
                            row['stage']='carry'
                        if ix==0 and job['A']<=u<job['A']+11:
                            row['bias_mm']=job['bias'][i]
                print(json.dumps(row),file=f)


class Audit55(unittest.TestCase):
    def test_layout_inference(self):
        # All four layouts have eight speed-by-seed wins. Four independent
        # signs give p=2/16, even when comparing to just two baseline trials.
        index = np.random.default_rng(43).integers(4, size=(1000, 4))
        a = np.ones((4, 8))
        b = np.zeros((4, 2))
        r = compare(a, b, index)
        self.assertEqual((r['n_left'], r['n_right'], r['pp'], r['p_exact']), (32, 8, 100., .125))
        self.assertIsNone(r['ci95_pp'])
        b[:2] = 1
        a[:2] = 0
        r = compare(a, b, index)
        self.assertEqual((r['gain_layouts'], r['loss_layouts'], r['pp'], r['p_exact']), (2, 2, 0., 1.))
        self.assertLess(r['ci95_pp'][0], 0.)
        self.assertRaises(ValueError, compare, a[1:], b, index)
        self.assertRaises(ValueError, compare, a+1, b, index)

    def test_strict_hold(self):
        h, c, cmd = fixture()
        self.assertTrue(measure(h, c, 0, 4, 16)['strict'])
        c[55, 0, 2] = .0
        r = measure(h, c, 0, 4, 16)
        self.assertEqual((r['proxy'], r['strict'], r['tail_held_steps']), ('held', False, 24))
        self.assertFalse(loss_metrics(h, c, 0, cmd, 4, 16)['unforced_loss'])

    def test_drop_vs_release(self):
        h, c, cmd = fixture()
        c[55:, 0, 2] = 0.
        r = loss_metrics(h, c, 0, cmd, 4, 16)
        self.assertTrue(r['strict_drop'] and r['unforced_loss'])
        self.assertEqual(r['separation_step'], 56)
        cmd[60, 13] = 4.5
        r = loss_metrics(h, c, 0, cmd, 4, 16)
        self.assertTrue(r['lost_proximity'])
        self.assertFalse(r['unforced_loss'] or r['strict_drop'])
        cmd[60, 13] = 1.9
        c[54, 0, 2] = 0.
        r = loss_metrics(h, c, 0, cmd, 4, 16)
        self.assertTrue(r['unforced_loss'])
        self.assertFalse(r['strict_drop'])

    def test_descent_and_miss(self):
        h, c, cmd = fixture()
        c[55:, 0, 2] = 0.
        h[55:, 9] = .154
        for expected in ('descent', 'miss'):
            self.assertEqual(measure(h, c, 0, 4, 16)['proxy'], expected)
            self.assertFalse(loss_metrics(h, c, 0, cmd, 4, 16)['unforced_loss'])
            c[:, 0, 2] = .0

    def test_test_panel(self):
        ids = list(range(20))
        jobs = [requested_job(b,ids[10*b:10*b+10],a,label,sd)
                for label in LABELS for b in (0,1) for sd in SEEDS for a in SPEEDS]
        plan = dict(split=dict(train=[56],val=[34],test=ids), jobs=jobs)
        self.assertEqual(len(panel(plan,'test')[0]),72)
        self.assertRaises(ValueError,panel,dict(plan,jobs=jobs[:-1]),'test')
        jobs[-1]['bias'][2] = [1,2,3]
        self.assertRaises(ValueError,panel,plan,'test')
        rows = []
        for j in jobs:
            for s in j['seeds']:
                ok = j['label']=='Joint' and s<6
                r = dict(label=j['label'],sd=j['sd'],seed=s,A=j['A'])
                for key in ('final','carry','first','first_strict','first_carry','first_unforced',
                            'strict_drop_episode','retry','missed_retry','false_retry','rescued',
                            'regrasp','expert_match'):
                    r[key]=ok
                rows.append(r)
        stat = effects(rows,ids,draws=100)['Joint-Mean']['final']
        self.assertEqual((stat['gain_layouts'],stat['gain'],stat['loss']),(6,36,0))
        self.assertAlmostEqual(stat['p_exact'],.03125)
        self.assertAlmostEqual(stat['p_holm'],.15625)
        self.assertRaises(ValueError,effects,rows[:-1],ids,100)

    def test_dev_end_to_end(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            ids=list(range(10))
            jobs = [requested_job(0,ids,a) for a in SPEEDS]
            plan = dict(split=dict(train=ids[:8],val=ids[8:],test=[50]),jobs=jobs)
            (base/PLAN).parent.mkdir()
            (base/PLAN).write_text(json.dumps(plan),encoding='utf8')
            dims=len(verifier54.NAMES)
            old=dict(features=verifier54.NAMES,classes=CLASSES,mean=[0.]*dims,std=[1.]*dims,
                     coef=[[0.]*4]*dims,intercept=[0.,1.,0.,0.])
            (base/verifier54.WEIGHTS).parent.mkdir(parents=True)
            (base/verifier54.WEIGHTS).write_text(json.dumps(old),encoding='utf8')
            tree = [[0,.5,1,2],[-1,1,0,0,0],[0,1.5,3,4],[-1,0,1,0,0],
                    [0,2.5,5,6],[-1,0,0,1,0],[-1,0,0,0,1]]
            new = dict(features=verifier55.NAMES,classes=CLASSES,trees=[tree])
            (base/verifier55.WEIGHTS).parent.mkdir(parents=True)
            (base/verifier55.WEIGHTS).write_text(json.dumps(new),encoding='utf8')
            (base/'weights/v053/Full_601.pt').write_bytes(b'fixture')
            (base/'artifacts/v01').mkdir(parents=True)
            (base/'artifacts/v01/norm.json').write_text('{}',encoding='utf8')
            for j in jobs:
                make_dev_batch(base,j)
            data=audit(base,'dev')
            self.assertEqual((data['n'],data['n_matched']),(20,10))
            t=data['summary']['Develop']
            self.assertEqual((t['retry'],t['lift'],t['regrasp'],t['rescued']),(14,6,8,14))
            self.assertEqual((t['first_strict'],t['final'],t['carry']),(6,20,20))
            self.assertEqual((t['first_correct'],t['old_correct']),(20,4))
            self.assertEqual(len((base/DEV/'attempts.csv').read_text().splitlines()),35)
            self.assertEqual(data['by_subset']['val']['Develop']['n'],4)


if __name__ == '__main__':
    unittest.main()
