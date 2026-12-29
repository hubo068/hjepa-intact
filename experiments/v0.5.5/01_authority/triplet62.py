"""Three 20 Hz real tasks, 48 train + 12 val tracks each. Run lock, check,
dino [--rank R --world W] once per GPU, then audit. Only dino imports CUDA.

records(part) yields (task, episode). load(task, episode) returns arrays.
Only state[:, :14] and dino from the present or past are model observations.
Keep action as recorded. Never expose task_index, instructions or future state.
No layout labels: episode separation cannot guarantee different physical scenes.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path('data/real')
OLD = Path('artifacts/v01/split.json')
OLD_CACHE = Path('cache/dino_s16_rgb224_v1')
CACHE = Path('cache/v055_real')
TASKS = ('put_blocks_to_color', 'pick_fruits_into_basket', 'press_button_in_order')
SPEC = ((361,45,45,20261226), (515,65,65,620501), (430,54,54,620502))
VIEWS = ('faceImg', 'leftImg', 'rightImg')
COLS = ('observation.state', 'action', 'timestamp', 'frame_index', 'episode_index')
RAW = ('state', 'action', 'timestamp', 'action_valid', 'camera_time')
VIS = ('dino', 'camera_time')
BACKBONE = '8d4795b8e4e327c6d841e15a2e3e6d88c45346256a43f8cdae8c26d92c806f7a'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f'.{os.getpid()}.part')
    with tmp.open('wb') as f:
        if p.suffix == '.json':
            f.write(json.dumps(data, indent=1, allow_nan=False).encode())
        else:
            np.savez(f, **data)
    tmp.replace(p)


def partition(index):
    train, val, test, seed = SPEC[index]
    n = train + val + test
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    full = dict(train=sorted(ids[:train]), val=sorted(ids[train:train+val]),
                test=sorted(ids[train+val:]))
    if index == 0:
        old = read(OLD)
        require(old['task'] == TASKS[0] and old['partitions'] == full,
                'v01 split differs from original, stop before opening any data')
        full = old['partitions']
    rng = random.Random(620510 + index)
    def sample(part, size):
        return sorted(i for b in range(6) for i in rng.sample(
            [e for e in full[part] if 6*e//n == b], size))
    return dict(seed=seed, n=n, partitions=full, pilot_seed=620510+index,
                dev=sample('train', 8), val=sample('val', 2),
                protocol='Six episode-ID bins. No physical layout IDs available.')


def split():
    sp = {task: partition(i) for i,task in enumerate(TASKS)}
    require(read(CACHE/'split.json') == sp, 'split drift')
    return sp


def root(task):
    category = 'execution_reasoning' if task == TASKS[0] else 'semantic_reasoning'
    return ROOT/category/task


def files(task, ep):
    d = root(task)
    return [d/f'data/chunk-000/episode_{ep:06d}.parquet'] + [
        d/f'videos/chunk-000/observation.images.{v}/episode_{ep:06d}.mp4' for v in VIEWS]


def lock():
    # Stat only for non-pilot tracks. Never open episodes.jsonl or task tables.
    sp, inodes, sizes = {}, set(), set()
    for index,task in enumerate(TASKS):
        sp[task] = partition(index)
        n = sp[task]['n']
        meta = read(root(task)/'meta/info.json')
        fields = meta['features']
        require(meta['fps'] == 20 and meta['total_episodes'] == n and
                meta.get('chunks_size', meta.get('chunk_size', 1000)) == 1000 and
                all(fields[k]['shape'] == [56] and fields[k]['dtype'] == 'float32'
                    and fields[k].get('names') is None for k in COLS[:2]) and
                all('observation.images.'+v in fields for v in VIEWS),
                ('unexpected real schema', task))
        for ep in range(n):
            stats = [p.stat() for p in files(task, ep)]
            sig = tuple(s.st_size for s in stats)
            require(min(sig) and sig not in sizes, ('empty or duplicate sizes', task, ep))
            sizes.add(sig)
            for s in stats:
                inode = (s.st_dev, s.st_ino)
                require(inode not in inodes, ('hard link collision', task, ep))
                inodes.add(inode)
    if not (CACHE/'split.json').exists():
        write(CACHE/'split.json', sp)
    return split()


def records(part):
    if part == 'train':
        part = 'dev'
    require(part in ('dev', 'val'), 'sealed partition')
    sp = split()
    return ((t, e) for t in TASKS for e in sp[t][part])


def paths(task, ep):
    sp = split()[task]
    require(ep in sp['dev'] + sp['val'], ('outside pilot', task, ep))
    return CACHE/task/f'{ep:06d}.npz', CACHE/task/f'{ep:06d}.dino.npz'


def raw_data(path, ep):
    task = path.parents[2].name
    paths(task,ep)  # Reject non-pilot episodes even when called directly.
    require(path == files(task,ep)[0], ('wrong source path',path))
    import pyarrow.parquet as pq
    tab = pq.read_table(path, columns=list(COLS), use_threads=False)
    s, a, t, f, e = [np.stack(tab[k].to_numpy()) for k in COLS]
    n = len(t)
    require(np.array_equal(f, np.arange(n)) and np.all(e == ep), ('indices', path))
    return dict(state=s, action=a, timestamp=t, action_valid=np.arange(n) < n-1)


def validate(x, path):
    s, a, t, valid = (x[k] for k in RAW[:4])
    n = len(t)
    require(n >= 11 and t.shape == (n,) and s.shape == a.shape == (n, 56)
            and s.dtype == a.dtype == np.float32
            and np.isfinite(s).all() and np.isfinite(a).all()
            and np.max(abs(t - np.arange(n)/20)) <= 1.e-5
            and valid.dtype == np.bool_ and np.array_equal(valid, np.arange(n) < n-1),
            ('20 Hz state/action schema or timestamps', path))


def load(task, ep, visual=True):
    raw, vis = paths(task, ep)
    with np.load(raw, allow_pickle=False) as z:
        x = {k: z[k] for k in RAW}
    validate(x, raw)
    t, times = x['timestamp'], x['camera_time']
    require(times.shape == (len(t), 3) and np.max(abs(times-t[:, None])) <= 1.e-5,
            ('video clock', raw))
    if visual:
        with np.load(vis, allow_pickle=False) as z:
            require(np.array_equal(times,z['camera_time']), ('stale camera times',vis))
            y = x['dino'] = z['dino']
        require(y.shape == (len(t), 3, 384) and y.dtype == np.float16 and np.isfinite(y).all(),
                ('visual features', vis))
    return x


def alignment(x):
    s, a = x['state'][:, :14], x['action'][:, :14]
    diff = np.abs(a[:-1] - s[1:])
    return dict(equal_next=bool(np.array_equal(a[:-1], s[1:])),
                max_next=float(diff.max()), mae_next=float(diff.mean()),
                mae_now=float(np.abs(a[:-1]-s[:-1]).mean()),
                mae_plus2=float(np.abs(a[:-2]-s[2:]).mean()),
                mismatched_steps=int(np.any(diff != 0,axis=1).sum()),
                max_each=diff.max(0).tolist(),
                timestamp_error=float(np.max(abs(x['timestamp']-np.arange(len(s))/20))))


def clocks(paths, ts):
    """Inspect packet presentation timestamps before any encoder runs."""
    import av
    times, tails, dims = [], [], []
    for path in paths:
        with av.open(str(path)) as vid:
            st = vid.streams.video[0]
            require(min(st.width,st.height) > 0 and st.average_rate == 20, ('camera', path))
            dims.append([st.width,st.height])
            pts = sorted(p.pts for p in vid.demux(st) if p.pts is not None)
            require(len(pts) >= len(ts), ('short video', path, len(pts), len(ts)))
            require(len(set(pts)) == len(pts), ('duplicate PTS',path))
            camera = np.array(pts[:len(ts)], dtype=np.float64)*float(st.time_base)
            err = float(np.max(abs(camera-ts)))
            require(err <= 1.e-5, ('camera time misaligned in seconds',path,err))
            times.append(camera)
            tails.append(len(pts)-len(ts))
    return np.stack(times, axis=1), tails, dims


def reusable(task, ep, n):
    if task != TASKS[0]:
        return None
    paths(task,ep)
    src = OLD_CACHE/f'{ep:06d}.npy'
    if not src.exists():
        return None
    cfg = read(OLD_CACHE/'config.json')
    expected = dict(model='vit_small_patch16_224.dino', sha256=BACKBONE,
                    resize='av bilinear 224 RGB letterbox 114', layout='time,camera,384',
                    cameras=['observation.images.'+v for v in VIEWS],
                    dtype='float16', compute='bf16', split_hash=sha(OLD))
    require(all(cfg[k] == v for k,v in expected.items()), 'v01 DINO config or split hash drift')
    y = np.load(src, mmap_mode='r', allow_pickle=False)
    require(y.shape == (n,3,384) and y.dtype == np.float16 and np.isfinite(y).all(),
            ('v01 cache size or numeric error',src))
    return src


def check():
    sp = lock()
    rows, seen, summary = [], {}, {}
    for part in ('dev', 'val'):
        for task, ep in records(part):
            out, _ = paths(task, ep)
            src, *views = files(task, ep)
            data = raw_data(src, ep)
            validate(data,src)
            t = data['timestamp']
            camera, tails, dims = clocks(views,t)
            data['camera_time'] = camera
            h = hashlib.sha256(data['state'].tobytes() + data['action'].tobytes()).hexdigest()
            require(h not in seen, ('duplicate pilot motion', out, seen.get(h)))
            seen[h] = (task,ep)
            if not out.exists():
                write(out, data)
            x = load(task, ep, visual=False)
            require(all(np.array_equal(x[k], data[k]) for k in RAW), ('stale raw', out))
            stats = alignment(x)
            if not stats['equal_next']:
                print('WARNING action differs from next state. Preserving original action.',
                      task, ep, stats['max_next'], stats['mismatched_steps'], flush=True)
            cached = reusable(task,ep,len(t))
            rows.append(dict(task=task, ep=ep, part=part, n=len(t), alignment=stats,
                             dimensions=dims, video_tail=tails, max_pts_error=float(
                                 np.max(abs(camera-t[:,None]))), reused=sha(cached) if cached else None,
                             parquet=sha(src), raw=sha(out), payload=h))
    for task in TASKS:
        rr = [r for r in rows if r['task'] == task]
        summary[task] = dict(tracks=len(rr), frames=sum(r['n'] for r in rr),
            equal_next=sum(r['alignment']['equal_next'] for r in rr),
            max_next=max(r['alignment']['max_next'] for r in rr),
            max_pts_error=max(r['max_pts_error'] for r in rr),
            extra_frames=sum(sum(r['video_tail']) for r in rr),
            reused=sum(bool(r['reused']) for r in rr))
    print(json.dumps(summary), flush=True)
    write(CACHE/'check.json', dict(split=sp, rows=rows, summary=summary))
    return rows


def stream(path, ts, batch, encode):
    """Match features.decode. Keep the first T frames only, after matching the PTS."""
    import av
    n, count = len(ts), 0
    dst = np.empty((n, 384), np.float16)
    rgb = np.full((batch, 224, 224, 3), 114, np.uint8)
    with av.open(str(path)) as vid:
        st = vid.streams.video[0]
        st.thread_count = 1
        scale = 224/max(st.width,st.height)
        w,h = round(st.width*scale), round(st.height*scale)
        x,y = (224-w)//2,(224-h)//2
        for i, frame in enumerate(vid.decode(video=0)):
            if i >= n:
                break
            require(frame.time is not None and abs(frame.time-ts[i]) <= 1.e-5
                    and (frame.width,frame.height)==(st.width,st.height), ('frame drift', path, i))
            rgb[i % batch, y:y+h, x:x+w] = frame.reformat(
                width=w, height=h, format='rgb24', interpolation='BILINEAR').to_ndarray()
            count = i+1
            if count % batch == 0 or count == n:
                start = i - i % batch
                dst[start:count] = encode(rgb[:count-start])
    require(count == n and np.isfinite(dst).all(), ('short video or invalid features', path))
    return dst


def jobs(rank, world):
    require(0 <= rank < world, 'require 0 <= rank < world')
    info = read(CACHE/'check.json')
    rows = info['rows']
    expected = [(p,t,e) for p in ('dev', 'val') for t,e in records(p)]
    require(info['split'] == split() and [(r['part'],r['task'],r['ep']) for r in rows]
            == expected, 'missing or inconsistent check manifest')
    return rows[rank::world]


def dino(rank, world, batch):
    rows = jobs(rank, world)
    require(batch > 0, 'positive batch required')
    import features as F
    import torch
    require(F.SHA == BACKBONE, 'DINO backbone drift')
    if torch.cuda.device_count() > 1:
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', rank)))
    model = None
    with torch.inference_mode():
        for r in rows:
            key = r['task'], r['ep']
            raw, out = paths(*key)
            require(sha(raw) == r['raw'], ('raw changed', raw))
            if not out.exists():
                ts = load(*key, visual=False)['camera_time']
                if r['reused']:
                    src = reusable(*key, len(ts))
                    require(src and sha(src) == r['reused'], ('v01 feature drift',src))
                    y = np.load(src, mmap_mode='r', allow_pickle=False)
                else:
                    if model is None:
                        model = F.backbone()
                    y = np.stack([stream(p, ts[:,i], batch, lambda x: F.encode(model, x).cpu().numpy())
                                  for i,p in enumerate(files(*key)[1:])], axis=1)
                write(out, dict(dino=y, camera_time=ts,
                                backbone=F.SHA, raw_sha=r['raw']))
                print('REUSE' if r['reused'] else 'DINO', rank, *key, len(ts), flush=True)
            with np.load(out, allow_pickle=False) as z:
                require(str(z['backbone']) == F.SHA and str(z['raw_sha']) == r['raw'],
                        ('stale features', out))
            load(*key)


def audit():
    rows = jobs(0, 1)
    counts, models = {}, set()
    for r in rows:
        key = r['task'], r['ep']
        raw, out = paths(*key)
        x = load(*key)
        require(len(x['state']) == r['n'] and sha(raw) == r['raw'], ('raw drift', raw))
        with np.load(out, allow_pickle=False) as z:
            require(str(z['raw_sha']) == r['raw'], ('stale features', out))
            models.add(str(z['backbone']))
        r['visual'] = sha(out)
        count = counts.setdefault(r['part'], {}).setdefault(r['task'], dict(tracks=0, frames=0))
        count['tracks'] += 1
        count['frames'] += r['n']
    require(models == {BACKBONE}, 'mixed or wrong backbones')
    write(CACHE/'complete.json', dict(rows=rows, counts=counts, fps=20, views=VIEWS,
                                    backbone=models.pop(), split_sha=sha(CACHE/'split.json')))
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['lock','check','dino','audit'])
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world', type=int, default=1)
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    if args.stage == 'lock':
        print({k:{'pilot':[len(v['dev']),len(v['val'])],
                  'partitions':[len(v['partitions'][p]) for p in ('train','val','test')]}
               for k,v in lock().items()})
    elif args.stage == 'check':
        print('checked', len(check()), 'episodes')
    elif args.stage == 'dino':
        dino(args.rank, args.world, args.batch)
    else:
        print(audit())
