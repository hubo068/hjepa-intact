"""Counterfactual sensor-only scores for the frozen confirmation traces."""
import json
import numpy as np
from pathlib import Path
from worker45 import predict, SENSORS
from audit45 import OUT
from detail45 import confusion


def main():
    report={}
    rows=json.loads((OUT/'confirm.json').read_text())['rows']
    with np.load('runs/v045_train/sensors.npz',allow_pickle=False) as z:
        head=dict(z)
    for method in ('intact','guarded'):
        checks=[]
        for row in rows:
            if row['variant']!=method:
                continue
            d=Path('runs')/row['run']
            logs=[x for x in map(json.loads,(d/'trace.jsonl').read_text().splitlines()) if x['i']==row['i']]
            for c in row['checks']:
                if c['score'] is None:
                    continue
                x=logs[c['step']//5]
                e=next(o for o in x['events'] if o['kind']=='decision')
                sensor=predict(head,np.array(e['features'][:len(SENSORS)]))
                assert sensor['recover']==c['sensors_same_frame']
                checks.append(dict(**c,seed=row['seed'],sensor_score=sensor['prob'],
                                   rules_same_frame=c['rule'] not in ('loaded','wrong_color')))
        result={k:confusion([(bool(c['truth']),c[k]) for c in checks])
                for k in ('recover','sensors_same_frame','rules_same_frame')}
        result['n']=len(checks)
        result['events']=[c for c in checks if c['truth'] or c['score']>=.5 or c['sensors_same_frame']
                          or c['rules_same_frame']]
        report[method]=result
        print(method,{k:v for k,v in result.items() if k!='events'})
        for c in result['events']:
            print(c['seed'],c['step'],c['truth'],round(c['score'],3),round(c['sensor_score'],3),c['rule'])
    (OUT/'counter.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
