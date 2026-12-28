"""Post-run diagnosis. Same-image comparisons never count as new episodes."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from learn45 import label, COLORS
from protocol45 import METHODS, ROUNDS

ROOT = Path('runs')
OUT = ROOT/'v045_report'


def confusion(pairs):
    return dict(tp=sum(y and p for y, p in pairs),
                fp=sum(not y and p for y, p in pairs),
                fn=sum(y and not p for y, p in pairs),
                tn=sum(not y and not p for y, p in pairs))


def summary(rows):
    result = {}
    for method in METHODS:
        selected = [r for r in rows if r['variant'] == method]
        ok = [r['steps'] for r in selected if r['success']]
        pairs = [(bool(c['truth']), c['recover']) for r in selected for c in r['checks']]
        events = [(r, e) for r in selected for e in r['events']]
        result[method] = dict(
            episodes=len(selected), completed=len(ok), median_success=median(ok) if ok else None,
            decisions=confusion(pairs),
            aborted_alignments=sum(e['kind']=='out_of_reach' for _, e in events),
            retry_plans=sum(e['kind']=='plan' and e['attempt']==2 for _, e in events),
            fixed_delays=sum(e['kind']=='fixed_delay' for _, e in events),
            successes_after_retry=[r['seed'] for r,e in events
                                   if e['kind']=='plan' and e['attempt']==2 and r['success']])
    same = [(r['seed'], c) for r in rows if r['variant']=='intact'
            for c in r['checks'] if c['score'] is not None]
    other = [c['sensors_same_frame'] for _, c in same]
    full = [c['recover'] for _, c in same]
    rules = [c['rule'] not in ('loaded','wrong_color') for _, c in same]
    truth = [bool(c['truth']) for _, c in same]
    result['same_input'] = dict(
        n=len(full),
        decisions={k: confusion(list(zip(truth, v))) for k,v in
                   [('geometry', rules), ('sensors', other), ('intact', full)]},
        changed=[dict(seed=seed, **c) for seed,c in same if c['sensors_same_frame']!=c['recover']])
    return result


def investigate(rows):
    details = []
    runs = defaultdict(dict)
    for r in rows:
        runs[r['run']][r['i']] = r
    for run, by_id in runs.items():
        with (ROOT/run/'trace.jsonl').open() as f:
            for line in f:
                x = json.loads(line)
                if x['i'] not in by_id:
                    continue
                r = by_id[x['i']]
                for e in x['events']:
                    if e['kind'] not in ('grasp','lost_contact','out_of_reach','missing','secure'):
                        continue
                    _, d, h = label(x)
                    raised = [c for c,z in zip(COLORS,h) if z>=.018]
                    angles = [1-2*(obj[3]**2+obj[4]**2) for obj in
                              [x['objects'][c+'_brick'] for c in COLORS]]
                    details.append(dict(seed=r['seed'], variant=r['variant'], success=r['success'],
                        step=5*x['q'], kind=e['kind'], color=e['color'],
                        verdict=e.get('verdict'), error_mm=e.get('error_mm'),
                        raised=raised, up_cos=angles, lift_mm=(1000*h).tolist(), pad_mm=(1000*d).tolist()))
    return details


def main():
    report = {}
    for group in ('random','probes'):
        rows = json.loads((OUT/(group+'.json')).read_text())['rows']
        if group=='random':
            assert len(rows)==len(METHODS)*len(sum(ROUNDS, []))
            assert set(sum(ROUNDS, [])).isdisjoint(json.loads((ROOT/'v045_train'/'summary.json').read_text())['seeds'])
        report[group] = summary(rows)
        print(group, json.dumps(report[group],ensure_ascii=False))
        report[group]['events'] = investigate(rows)
    (OUT/'detail.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
