"""Synthetic recovery branch panels. No simulator, GPU or project data."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest

import score56 as s


def row(i,a,first=False):
    branches = {name:dict(ok=not first and i==1 and name=='relocate',
                           steps=50 if name=='lift' else 250,mm=50. if name=='lift' else 200.)
                for name in s.MOVES}
    pred = {name:dict(p=float(v['ok']),mm=v['mm']+10.) for name,v in branches.items()}
    votes = dict(INTACT=[dict(sd=d,action=('accept' if i!=1 else 'lift' if d==603 else 'relocate'),
                              pred=pred) for d in (601,602,603)],
                 Obs=[dict(sd=d,action='lift',pred=pred) for d in (603,602,601)],
                 Fixed=[dict(sd=601,action='relocate' if first else 'accept',pred=None)])
    return dict(seed=i,A=a,case='edge',split='test',
                first=dict(ok=first,truth='held' if first else 'miss',pred='held'),
                branches=branches,votes=votes)


def make():
    return [row(i,a,i==2) for i in (1,2,3) for a in (7,10)]


class Score56(unittest.TestCase):
    def test_counts_and_cost(self):
        data=s.score(make(),draws=500)
        v=data['summary']['INTACT']
        self.assertEqual((v['n'],v['layouts'],v['n_sd'],v['votes'],v['final_votes']),(6,3,3,18,10))
        self.assertAlmostEqual(v['final'],10/3)
        self.assertAlmostEqual(v['rescued'],4/3)
        self.assertEqual((v['missed_retry'],v['avoidable_miss'],v['lost']),(2,0,0))
        self.assertAlmostEqual(v['skipped_required_regrasp'],2/3)
        self.assertAlmostEqual(v['recovery_rate'],1/3)
        self.assertEqual(data['summary']['Fixed']['lost'],2)
        self.assertEqual(data['summary']['Fixed']['votes'],6)
        self.assertAlmostEqual(v['steps'],(2*250+50)/9)
        self.assertAlmostEqual(v['mm'],(2*200+50)/9)
        self.assertAlmostEqual(v['utility'],s.utility(10/18,v['steps'],v['mm']))
        self.assertAlmostEqual(v['brier'],0.)
        self.assertAlmostEqual(v['logloss'],0.)
        self.assertAlmostEqual(v['mm_mae'],10.)
        self.assertAlmostEqual(v['cost_mae'],.0002)
        self.assertIsNone(data['summary']['Fixed']['brier'])
        self.assertEqual((data['oracle']['upper'],data['oracle']['branch_success']),(4,2))
        self.assertEqual(data['oracle_failures']['n'],4)

    def test_pairing_and_failures(self):
        data=s.score(make(),draws=500)
        self.assertEqual(data['by_sd'][603]['INTACT']['final'],2.)
        self.assertEqual(data['by_speed'][7]['Obs']['n'],3)
        self.assertEqual(data['by_truth']['miss']['INTACT']['n'],4)
        decision=next(r for r in data['failures'] if r['control']=='Obs' and r['subset']=='failed_different')
        self.assertAlmostEqual(decision['state_equiv'],2+4/3)
        self.assertAlmostEqual(decision['gain'],4/3)
        self.assertAlmostEqual(decision['loss'],0.)
        self.assertEqual(data['effects']['INTACT-Fixed']['final']['n'],6)
        v=data['effects']['INTACT-Obs']['recovery_rate']
        self.assertAlmostEqual(v['delta'],1/3)
        self.assertEqual(v['layouts'],2)
        self.assertEqual(v['n'],4)

    def test_exact_layout_inference(self):
        panel = [row(1,a) for i in range(6) for a in (7,10)]
        for k,x in enumerate(panel):
            x['seed']=k//2
        d=s.score(panel,draws=200)
        v=d['effects']['INTACT-Obs']['final']
        self.assertEqual((v['n'],v['layouts'],v['gain_layouts']),(12,6,6))
        self.assertAlmostEqual(v['p_exact'],2/64)
        self.assertAlmostEqual(v['p_holm'],4/64)
        self.assertIsNone(v['ci95_pp'])
        # Partial controls are disclosed, with no deletion from intact comparisons.
        del panel[1]['votes']['Fixed']
        d=s.score(panel,draws=200)
        self.assertEqual(d['omitted'],{'Fixed':11})
        self.assertEqual(d['effects']['INTACT-Obs']['final']['n'],12)

    def test_incomplete(self):
        self.assertRaises(ValueError,s.score,make()[:-1])
        self.assertRaises(ValueError,s.score,make()+make())
        d=make()
        d[1]['votes']['Fixed'][0]['sd']=909
        self.assertRaises(ValueError,s.score,d)
        d=make()
        d[1]['votes']['INTACT'][0]['pred']['lift']['mm']=float('nan')
        self.assertRaises(ValueError,s.score,d)
        d=make()
        d[1]['branches']['search']['mm']=-.01
        self.assertRaises(ValueError,s.score,d)

    def test_jsonl_roundtrip(self):
        with TemporaryDirectory() as tmp:
            d=make()+[dict(split='train')]
            file=Path(tmp)/'test.jsonl'
            file.write_text(''.join(json.dumps(r)+'\n' for r in d),encoding='utf8')
            out=Path(tmp)/'report'
            data=s.score(file,out,draws=500)
            self.assertEqual(json.loads((out/'scores.json').read_text())['summary'],data['summary'])
            self.assertEqual(len((out/'actions.csv').read_text().splitlines()),1+6*7)

    def test_no_failed_first(self):
        d=s.score([row(i,a,True) for i in range(2,21) for a in s.SPEEDS],draws=100)
        self.assertNotIn('recovery_rate',d['effects']['INTACT-Fixed'])
        self.assertIsNone(d['summary']['INTACT']['recovery_rate'])
        self.assertEqual(d['effects']['INTACT-Fixed']['utility']['test'],'monte_carlo')


if __name__=='__main__':
    unittest.main()
