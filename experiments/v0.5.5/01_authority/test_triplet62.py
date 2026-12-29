"""CPU-only synthetic tests. Neither datasets nor pretrained models are opened."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

import triplet62 as t


def raw(path, ep):
    shift = 1000*t.TASKS.index(path.parents[2].name) + ep
    x = np.arange(13*56, dtype=np.float32).reshape(13,56) + shift
    return dict(state=x[:12].copy(), action=x[1:].copy(), timestamp=np.arange(12)/20,
                action_valid=np.arange(12)<11)


def fake_files(task, ep):
    # Synthetic stat without touching any real episodes.
    base = 10000*t.TASKS.index(task)+ep*4
    return [NS(stat=lambda i=i:NS(st_size=base+i, st_dev=0, st_ino=base+i))
            for i in range(1,5)]


class TestTriplet(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        mock = patch.multiple(t, ROOT=base/'real', OLD=base/'old.json',
                              CACHE=base/'cache', OLD_CACHE=base/'oldcache', raw_data=raw)
        mock.start()
        self.addCleanup(mock.stop)
        seq = list(range(451))
        t.random.Random(20261226).shuffle(seq)
        old = dict(task=t.TASKS[0], partitions=dict(train=sorted(seq[:361]),
                   val=sorted(seq[361:406]), test=sorted(seq[406:])))
        t.write(t.OLD, old)
        for task,n in zip(t.TASKS, (451,645,538)):
            fields = {k:dict(shape=[56], names=None, dtype='float32') for k in t.COLS[:2]}
            fields.update({'observation.images.'+v: {} for v in t.VIEWS})
            t.write(t.root(task)/'meta/info.json', dict(total_episodes=n, fps=20, features=fields))
        with patch.object(t,'files',fake_files):
            self.sp = t.lock()

    def test_lock_and_seal(self):
        self.assertEqual(len(list(t.records('dev'))), 144)
        self.assertEqual(len(list(t.records('val'))), 36)
        self.assertEqual(list(t.records('train')),list(t.records('dev')))
        for task,spec in zip(t.TASKS,t.SPEC):
            sp = self.sp[task]
            full = sp['partitions']
            self.assertEqual([len(full[k]) for k in ('train','val','test')],list(spec[:3]))
            self.assertEqual(sorted(sum(full.values(),[])),list(range(sp['n'])))
            for name,part,n in [('dev','train',8),('val','val',2)]:
                self.assertLessEqual(set(sp[name]),set(full[part]))
                self.assertEqual([sum(6*i//sp['n'] == b for i in sp[name]) for b in range(6)], [n]*6)
            with self.assertRaises(ValueError):
                t.load(task,full['test'][0])
            with self.assertRaises(ValueError):
                t.load(task,min(set(full['train'])-set(sp['dev'])))
        with self.assertRaises(ValueError):
            t.records('test')
        self.sp[t.TASKS[0]]['dev'].reverse()
        t.write(t.CACHE/'split.json',self.sp)
        with self.assertRaises(ValueError):
            t.records('dev')

    def test_legacy_drift_and_collision(self):
        with patch.object(t,'files',lambda k,e:fake_files(k,0)):
            with self.assertRaisesRegex(ValueError,'duplicate'):
                t.lock()
        wrong = t.read(t.OLD)
        wrong['partitions']['train'].reverse()
        t.write(t.OLD,wrong)
        with self.assertRaisesRegex(ValueError,'v01 split'):
            t.split()

    def test_alignment_and_cache_reuse(self):
        task,ep = next(t.records('dev'))
        x = raw(t.files(task,ep)[0],ep)
        self.assertTrue(t.alignment(x)['equal_next'])
        x['action'][1,2] += 1
        self.assertEqual(t.alignment(x)['max_next'],1)
        t.validate(x,'valid disagreement')
        x['timestamp'][2] += .05
        with self.assertRaises(ValueError):
            t.validate(x,'bad clock')
        cfg = dict(model='vit_small_patch16_224.dino', sha256=t.BACKBONE,
                   resize='av bilinear 224 RGB letterbox 114', layout='time,camera,384',
                   cameras=['observation.images.'+v for v in t.VIEWS],
                   dtype='float16', compute='bf16', split_hash=t.sha(t.OLD))
        t.write(t.OLD_CACHE/'config.json',cfg)
        src = t.OLD_CACHE/f'{ep:06d}.npy'
        np.save(src,np.zeros((12,3,384),np.float16))
        self.assertEqual(t.reusable(task,ep,12),src)
        with self.assertRaises(ValueError):
            t.reusable(task,ep,13)
        t.write(t.OLD_CACHE/'config.json',dict(cfg,split_hash='wrong'))
        with self.assertRaises(ValueError):
            t.reusable(task,ep,12)

    def test_shards_and_resume(self):
        selected = {p:list(t.records(p))[::stride] for p,stride in [('dev',48),('val',12)]}
        for task,ep in selected['dev']+selected['val']:
            src = t.files(task,ep)[0]
            src.parent.mkdir(exist_ok=True,parents=True)
            src.write_bytes(b'mock')
        def clocks(paths,ts):
            return np.stack([ts]*3,1),[1]*3,[[1280,720],[640,480],[640,480]]
        calls = []
        def fake(path, ts, batch, encode):
            calls.append(path)
            return np.ones((len(ts),384), np.float16)
        torch = NS(inference_mode=contextlib.nullcontext, cuda=NS(device_count=lambda:1))
        features = NS(SHA=t.BACKBONE, backbone=lambda:None)
        with patch.multiple(t, lock=lambda:self.sp, records=lambda p:iter(selected[p]),
                            clocks=clocks, stream=fake), patch.dict(
                                sys.modules, torch=torch, features=features), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(len(t.check()),6)
            self.assertEqual([len(t.jobs(i,4)) for i in range(4)],[2,2,1,1])
            t.dino(0,2,4)
            t.dino(1,2,4)
            t.dino(0,1,4)
            self.assertEqual(len(calls), 3*6)
            self.assertEqual(t.audit()['val'][t.TASKS[0]]['frames'],12)
        key = selected['dev'][0]
        self.assertEqual(set(t.load(*key)),set(t.RAW+t.VIS))
        raw_path, vis_path = t.paths(*key)
        with np.load(vis_path) as f:
            vis = dict(f)
        vis['camera_time'][2,1] += .05
        t.write(vis_path,vis)
        with self.assertRaises(ValueError):
            t.load(*key)

    def test_stream_tail_and_pts(self):
        ts = np.arange(7)/20
        frames = [NS(time=i/20, width=1280, height=720, pts=i,
                     reformat=lambda **_:NS(to_ndarray=lambda:9)) for i in range(8)]
        st = NS(width=1280, height=720, average_rate=20, time_base=.05)
        video = NS(streams=NS(video=[st]), decode=lambda **_:iter(frames), demux=lambda _:frames)
        sizes = []
        def encode(rgb):
            sizes.append(len(rgb))
            self.assertTrue(np.all(rgb[:,:49] == 114) and np.all(rgb[:,49:175] == 9))
            return np.zeros((len(rgb),384))
        with patch.dict(sys.modules, av=NS(open=lambda _:contextlib.nullcontext(video))):
            times, tails, dims = t.clocks(['synthetic']*3,ts)
            self.assertEqual(tails,[1]*3)
            self.assertEqual(dims,[[1280,720]]*3)
            np.testing.assert_allclose(times[:,0],ts)
            t.stream('synthetic', ts, 3, encode)
            self.assertEqual(sizes, [3,3,1])
            frames[1].pts = 0
            with self.assertRaisesRegex(ValueError,'duplicate'):
                t.clocks(['synthetic'],ts)
            del frames[-2:]
            with self.assertRaisesRegex(ValueError,'short'):
                t.clocks(['synthetic'],ts)
            with self.assertRaisesRegex(ValueError,'short'):
                t.stream('synthetic',ts,3,encode)


if __name__ == '__main__':
    unittest.main()
