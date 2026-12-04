"""Install the hash-pinned local WASI dependency during setup, never at training time."""
import hashlib
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def install():
    from scripts.train_grpo import load_config
    lock=json.loads((ROOT/'configs/wasi-runtime.lock.json').read_text(encoding='utf-8'))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path)
    args=parser.parse_args()
    destination=args.destination or Path(load_config()['sandbox']['runtime_dir'])
    destination.mkdir(parents=True,exist_ok=True)
    def fetch(url,path,expected):
        if not path.exists():
            urllib.request.urlretrieve(url,path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Runtime download hash mismatch: {path.name}')
    wheels=destination/'wheels'
    wheels.mkdir(exist_ok=True)
    metadata=json.load(urllib.request.urlopen('https://pypi.org/pypi/wasmtime/'+lock['wasmtime_version']+'/json',timeout=30))
    wheel_key='windows_wheel' if sys.platform=='win32' else 'wheel'
    package=next(item for item in metadata['urls'] if item['filename']==lock[wheel_key])
    if package['digests']['sha256']!=lock[wheel_key+'_sha256']:
        raise ValueError('PyPI wheel differs from the frozen lock')
    wheel=wheels/lock[wheel_key]
    fetch(package['url'],wheel,lock[wheel_key+'_sha256'])
    if not (destination/'site-packages/wasmtime').exists():
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',
                        str(destination/'site-packages'),str(wheel)],check=True)
    archive=destination/'python-3.12.0-wasi-sdk-20.0.tar.gz'
    fetch(lock['python_archive_url'],archive,lock['python_archive_sha256'])
    if not (destination/'python/bin/python-3.12.0.wasm').exists():
        (destination/'python').mkdir(parents=True,exist_ok=True)
        with tarfile.open(archive) as source:
            # Extract only explicit hash-locked files, never archive-selected paths/links.
            for name,expected in lock['files'].items():
                member=source.getmember(name)
                if not member.isfile() or '..' in Path(name).parts or Path(name).is_absolute():
                    raise ValueError('Unexpected runtime archive member')
                payload=source.extractfile(member).read()
                if hashlib.sha256(payload).hexdigest()!=expected:
                    raise ValueError('Runtime member hash mismatch: '+name)
                path=destination/'python'/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(payload)
    sys.path.insert(0,str(ROOT/'src'))
    from python_fixer.sandbox.wasi import WasiPolicy,WasiSandbox
    WasiSandbox(WasiPolicy(str(destination))).available()
    print('Local WASI runtime installed and hash-verified. No training started.')


if __name__=='__main__':
    install()
