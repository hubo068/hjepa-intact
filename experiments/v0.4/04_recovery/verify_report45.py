"""Reconcile the local or A10 report tables with independent first-episode exports."""
import csv
import hashlib
import json
from pathlib import Path
import re


def main():
    root=Path(__file__).resolve().parent
    if root.name=='04_recovery': root=root.parents[2]
    if root.name=='src' and (root.parent/'docs').is_dir():
        root=root.parent/'docs'
    md=(root/'V04_recovery.md').read_text(encoding='utf-8')
    links=set(re.findall(r'\]\(([^)]+)\)',md))
    for link in links:
        if re.fullmatch(r'\w+45\.py', link):
            assert Path(__file__).with_name(link).is_file(),link
            continue
        assert (root/link).is_file(),link
    base=root/'results/runs/v045_report'
    tests=set()
    seeds=set()
    train=set(json.loads((base/'training.json').read_text())['seeds'])
    for name,n in [('development',22),('random',48),('probes',12),('post',16),('confirm',32)]:
        rows=json.loads((base/(name+'.json')).read_text())['rows']
        with (base/(name+'.csv')).open(encoding='utf-8',newline='') as f:
            table=list(csv.DictReader(f))
        assert len(rows)==len(table)==n
        ids={}
        for r,t in zip(rows,table):
            key=(r['run'],r['i'])
            assert key not in tests
            tests.add(key)
            assert key==(t['run'],int(t['slot']))
            for field in ('seed','steps','success','false_alarms'):
                assert r[field]==int(t[field]),(name,key,field)
            assert t['variant']==r['variant']
            assert r['success'] or r['steps']==600
            if name=='development':
                continue
            item=ids.setdefault(r['seed'],{})
            assert r['variant'] not in item
            item[r['variant']]=str(r['steps']) if r['success'] else '超时'
        if name=='development':
            continue
        if name in ('random','confirm'):
            assert set(ids).isdisjoint(train | seeds)
            seeds.update(ids)
        for seed,values in ids.items():
            order=['geometry','delay','sensors','intact']
            if name=='post':
                order=['intact','guarded']
            if name=='confirm':
                order=['geometry','delay','intact','guarded']
            assert set(values)==set(order)
            text=' | '.join(values[k] for k in order)
            assert any(str(seed) in line and text in line for line in md.splitlines() if line.startswith('|')), (seed,text)
    assert len(tests)==130 and len(seeds)==20
    print(len(tests),'episodes,',len(seeds),'fresh layouts,',len(links),'valid links')
    print(hashlib.sha256((root/'V04_recovery.md').read_bytes()).hexdigest())


if __name__=='__main__':
    main()
