"""Scope check for the next phase. Read only task-level metadata and installed sources."""
import json,hashlib,re
from pathlib import Path
from study51 import save,digest
ROOT=Path('runtime/isaac04/sim/src/maniparena_sim')
TASKS={'put_blocks_to_color':('sort_blocks','all_objects_on_destinations'),
       'pick_fruits_into_basket':('fruits_to_basket','all_objects_in_basket'),
       'press_button_in_order':('buttons_contact','contacts_all_buttons_once')}
def main(out):
    rows={}
    for k in ['real','sim']:
        paths=sorted((Path('data')/k).glob('*/*/meta/info.json' if k=='real' else '*/meta/info.json'))
        tasks={}
        for p in paths:
            x=json.loads(p.read_text());task=p.parents[1].name
            item=dict(episodes=x['total_episodes'],fps=x['fps'],info=str(p),sha=digest(p))
            if task in TASKS:
                f=p.parent/'tasks.jsonl'
                item.update(instructions=[json.loads(line)['task'] for line in f.read_text().splitlines()],
                  features={name:v['shape'] for name,v in x['features'].items()},tasks_sha=digest(f))
            tasks[task]=item
        rows[k]=dict(tasks=tasks,n=len(tasks),episodes=sum(x['episodes'] for x in tasks.values()))
    t=ROOT/'terms/terminations.py'
    installed={}
    for name,(key,func) in TASKS.items():
        b=ROOT/f'task/builders/{key}_builder.py'
        code=b.read_text()
        assert 'def '+func+'(' in t.read_text() and 'func='+func in code
        thresholds={k:float(v) for k,v in re.findall(r'"(\w+_threshold)":\s*([0-9.]+)',code)}
        installed[name]=dict(task=key,func=func,thresholds=thresholds,path=str(b),sha=digest(b))
        print(name,rows['real']['tasks'][name]['episodes'],rows['sim']['tasks'][name]['episodes'],thresholds)
    save(out,dict(metadata=rows,simulator=installed,terms=str(t),sha=digest(t),real_split_sha=digest('artifacts/v01/split.json'),norm_sha=digest('artifacts/v01/norm.json')))
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
