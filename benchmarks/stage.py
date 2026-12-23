"""Stage each verified model in temporary local storage. Original weights are read-only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(os.environ['Q'])
arch = root/'current'
job = Path(os.environ['J'])
run = Path(__file__).with_name('replay.py').resolve()
manifest = (job/'locks/weights.sha256').read_text().splitlines()


def copy(a):
    checksum, name = a.split()
    data = hashlib.sha256()
    target = dest/Path(name).name
    with (root/name).open('rb',buffering=0) as src, target.open('xb') as out:
        while b := src.read(8*1024**2):
            data.update(b)
            out.write(b)
    assert data.hexdigest()==checksum
    print('STAGED',target.name)


for tag in ('q7','m7'):
    disk = next(d for d in ('/tmp','/dev/shm') if shutil.disk_usage(d).free > 17*1024**3)
    with tempfile.TemporaryDirectory(prefix='kvbench-',dir=disk) as tmp:
        cwd = Path(tmp)
        for directory in (arch, arch/'round25'):
            (cwd/'round25').mkdir(exist_ok=True)
            for f in directory.iterdir():
                name = f.relative_to(arch)
                if str(name) not in ('round25','round25/m7','q7'):
                    (cwd/name).symlink_to(f)
        dest = cwd/('q7' if tag=='q7' else 'round25/m7')
        dest.mkdir()
        todo = [x for x in manifest if x.split()[1].startswith(f'models/{tag}/')]
        assert len(todo)==10
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(copy, todo))
        subprocess.run([sys.executable,'-Bu',str(run),tag],cwd=cwd,check=True)
