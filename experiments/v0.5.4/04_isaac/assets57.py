"""Resolve only the project's official LFS placeholders, pinned by size and digest."""
from pathlib import Path
from study51 import digest
from concurrent.futures import ThreadPoolExecutor
import subprocess
rev='8b1b53ddeec188da527e8004b0ecc9745b6469fb'
base=Path('runtime/isaac04/sim')
cache=Path('runtime/isaac04/pkgs/v054_assets')
cache.mkdir(exist_ok=True)
def stage(name):
    f=base/name
    back=cache/(f.name+'.pointer')
    if f.stat().st_size<180 and f.read_text().startswith('version https://git-lfs.github.com/spec/v1'):
        if not back.exists():back.write_bytes(f.read_bytes())
        assert back.read_bytes()==f.read_bytes()
    h=back.read_text().split('sha256:')[1].split()[0]
    size=int(back.read_text().split('size ')[1])
    if f.stat().st_size!=size or digest(f)!=h:
        assert f.read_bytes()==back.read_bytes()
        t=cache/(f.name+'.part')
        subprocess.run(['curl','-fsSL','--max-time','45','--retry','2',
          'https://media.githubusercontent.com/media/maniparena/maniparena-sim/'+rev+'/'+str(name),'-o',str(t)],check=True)
        assert t.stat().st_size==size and digest(t)==h
        assert f.read_bytes()==back.read_bytes()
        t.replace(f)
    print(h,name,flush=True)
    return h+'  '+str(f)
if __name__=='__main__':
    paths=sorted([x.relative_to(base) for k in ('apple','banana','bread','pear','platform_pink','button_color','button') for x in (base/'assets/objects'/k).glob('*.usd') if x.stat().st_size<180 or (cache/(x.name+'.pointer')).exists()])
    with ThreadPoolExecutor(4) as pool:lines=list(pool.map(stage,paths))
    (cache/'files.sha256').write_text('\n'.join(lines)+'\n')
