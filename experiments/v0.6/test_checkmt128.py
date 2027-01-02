"""Synthetic regression cases for local MT128 evidence checks only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import checkmt128 as c
import mt128 as m
import mt128live as live


class Receipt(unittest.TestCase):
    def test_recompute_tests_and_detect_tampering(self):
        roots={t:{"6":list(range(6)),"48":list(range(48)),"val":list(range(48,60))} for t in m.TASKS}
        data = dict(task=np.repeat(np.arange(3),96),ep=np.tile(np.repeat(np.arange(48),2),3))
        rng=np.random.default_rng(10)
        details={}
        models={}
        for seed in m.SEEDS:
            for k,g,tasks,ix,parent in m.jobs(data,roots,seed):
                models[k]=dict(seed=seed,group=g,updates=len(ix),actor_after="a",actor_before="b",
                               gradient={"actor":1.},sha=k,tasks=[m.TASKS[t] for t in tasks])
                details[k]=dict(sha=k,scores={m.TASKS[t]:dict(windows=240,episodes=roots[m.TASKS[t]]["val"],
                    **{v:rng.random(12).tolist() for v in m.X.METRICS}) for t in tasks})
        v=dict(m.summarize(details),details=details,jobs=38,updates=5400,roots=roots,manifest="test")
        out=dict(verify=v,evaluate=v,fit={"0":dict(manifest="test",models=models)})
        spec=dict(study=dict(roots=roots,inputs=list(m.old.LOCKS),hashes=m.old.LOCKS))
        c.fit_audit(spec,out,m.old.LOCKS)
        v["tests"]["6_MT2-MT1_buttons"]["holm"]=2.
        with self.assertRaises(AssertionError):
            c.fit_audit(spec,out,m.old.LOCKS)

    def test_zero_trial_scores_are_valid_and_missing_data_blocks(self):
        with TemporaryDirectory() as td:
            d=Path(td)
            files={"weights/v06_mt128/fit.json":"f","weights/v06_mt128/norm.json":"n"}
            models={}
            batch=[]
            jobs=[]
            for t,name in enumerate(live.TASKS):
                rows=[]
                g="MT3"
                key=m.key(live.SEED,48,g,t)
                models[key]=dict(sha="w")
                files["weights/v06_mt128/"+key+".pt"]="w"
                seeds=live.roots("dev",t)
                run=f"v06_mt128_dev_{t}_MT3"
                jobs.append(dict(task=name,policy=g,key=key,weights="w",task_id=t,training=12801,
                                 norm="n",packets=118,stage="dev",extend=True,run=run,seeds=seeds))
                for s in seeds:
                    row=dict(group=g,task=name,training=12801,seed=s,native=False,proxy=False,
                             native_at=None,drop_at=None,native_any=False,dropped=False,proxy_raw=False,
                             strict=False if t==0 else None,home=False,near=False,min_mm=200.,
                             native_agrees=True,settled={},tracking_mm=0.,task_edits=0,edits=0,
                             native_error=[0,0,0],edit_fifth=0,total=7980)
                    if t==2:
                        row.update(card=None,triggered=None,order_ok=None,contact_all=False,touched=0)
                    rows.append(row)
                batch.append(dict(job=run,latency_ms=[0.,1.,2.],over_budget=0,rows=rows,
                    source={k:"a"*64 for k in ("state.npz","network.npz","config.json","result.json","trace.jsonl")}))
            plan=d/"plan.json"
            c.save(plan,dict(files=files,plan=dict(budget=dict(episodes=30))))
            unit=dict(n=10,native=0,native_any=0,dropped=0,proxy=0,proxy_raw=0,
                      home=0,near=0,native_agrees=10,edits=0,fifth=0,tracking_mm=0.)
            summary={k:{"MT3":unit} for k in live.TASKS}
            log={"0":dict(models=models,norm="n",manifest="f")}
            items=[]
            args=(d,"v06_mtdev128",dict(jobs=jobs),dict(verify=dict(records=batch,summary=summary,episodes=30)),
                  plan,c.digest(plan),items)
            with patch.dict("sys.modules",{"review88":SimpleNamespace(result=lambda *args:log)}):
                c.audit(*args)
                self.assertEqual(len(items),3)
                for name,kind,path in items:
                    e=c.load(path)["experiment"]
                    entries=[json.loads(x) for x in (path.parent/e["results"]).read_text().splitlines()]
                    self.assertEqual(len(entries),30)
                    self.assertTrue(all(x["score"]==0 and x["status"]=="ok" for x in entries))
                batch[0]["rows"].pop()
                with self.assertRaises(AssertionError):
                    c.audit(*args)
