"""Exercise the reduced schedule without touching GPUs or creating an Isaac app."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from probe111 import jobs


class Assignment(TestCase):
    def test_every_job_once(self):
        for run,n,sizes in [("v056_roots108",2,[1,1]),("v056_pair109",16,[6,5,5])]:
            with TemporaryDirectory() as tmp, patch.dict(os.environ,PROJECT="",CUDA_VISIBLE_DEVICES=""):
                d=Path(tmp)/"runs"/run
                d.mkdir(parents=True)
                tasks=[dict(run=str(i)) for i in range(n)]
                (d/"schedule.json").write_text(json.dumps(tasks))
                os.environ["PROJECT"]=tmp
                os.environ["CUDA_VISIBLE_DEVICES"]=",".join(map(str,range(len(sizes))))
                packs=[jobs(run,i) for i in range(len(sizes))]
                self.assertEqual(list(map(len,packs)),sizes)
                self.assertCountEqual(sum(packs,[]),tasks)
                self.assertRaises(AssertionError,jobs,run,len(sizes))
                self.assertRaises(AssertionError,jobs,run,3)
                os.environ["CUDA_VISIBLE_DEVICES"]="0,1,2,3"
                self.assertRaises(AssertionError,jobs,run,0)
                self.assertRaises(KeyError,jobs,"other",0)
