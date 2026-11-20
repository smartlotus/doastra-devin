"""Can local exact-library overlay. No simulator/model construction or provider calls."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / '.runtime/can_kaggle_20261026/runtime009'
REPORT = ROOT / 'reports/can_kaggle_20261026/runtime009'
sys.path.insert(0,str(ROOT/'research/can_kaggle_20261026'))
from runtime_environment import clean_can_environment

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def save(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')

def probe():
    import ctypes
    import platform
    mapping=json.loads((BASE/'LIBRARY_MAP.json').read_text())
    for row in mapping['files']:
        assert sha(Path(row['mapped_path']))==row['sha256']
    # Dynamic linkage only. Never call OSMesaCreateContext or any simulator API.
    handles=[ctypes.CDLL(str(BASE/'lib'/name),mode=ctypes.RTLD_LOCAL)
             for name in ('libz.so.1','liblzma.so.5','libOSMesa.so.8')]
    import zlib,lzma
    data=b'can-runtime009-static-payload'
    assert zlib.decompress(zlib.compress(data))==data
    assert lzma.decompress(lzma.compress(data))==data
    loaded=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields=line.split()
        if len(fields)>=6 and fields[-1].startswith('/'):
            loaded.add(str(Path(fields[-1]).resolve()))
    actual=[]
    for row in mapping['files']:
        resolved=str(Path(row['mapped_path']).resolve())
        actual.append(dict(original_path=row['original_path'],mapped_path=resolved,
                           loaded=resolved in loaded,sha256=sha(Path(resolved))))
    assert all(row['loaded'] for row in actual)
    save(REPORT/'DYNAMIC_RESULT.json',dict(status='EXACT_LIBRARY_OVERLAY_LOADED_NO_NATIVE_QUALIFICATION',
        python=sys.version,machine=platform.machine(),libc=platform.libc_ver(),files=actual,
        dynamic_library_loads=3,stdlib_roundtrips=['zlib','lzma'],simulator_calls=0,
        model_calls=0,context_creation_calls=0,qualification_updates=0,
        map_sha256=sha(BASE/'LIBRARY_MAP.json')))
    print('18 exact libraries mapped and loaded; zlib/lzma roundtrips PASS; no context/model')

def prepare():
    if sys.platform!='linux':raise RuntimeError('Use existing WSL')
    source_report=ROOT/'reports/can_kaggle_20261026/library_source008/RESULT.json'
    source=json.loads(source_report.read_text())
    archive=ROOT/'.runtime/can_kaggle_20261026/environment_restore006/environment.tar'
    assert sha(archive)=='db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2'
    assert shutil.disk_usage(BASE).free-15881080>3*1024**3
    lib=BASE/'lib';lib.mkdir()
    receipt=[]
    for row in source['matches']:
        path=ROOT/row['path'].replace('\\','/')
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
        target=lib/path.name
        with path.open('rb') as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)
        assert sha(target)==row['sha256']
        receipt.append(dict(source=str(path),target=str(target),sha256=sha(target),bytes=target.stat().st_size))
    with tarfile.open(archive,'r:') as tar:
        static=json.load(tar.extractfile('run/OSMESA_STATIC.json'))
        member=tar.getmember('system_prefix/usr/lib/x86_64-linux-gnu/libOSMesa.so.8.0.0')
        assert member.size==15565176
        target=lib/'libOSMesa.so.8.0.0'
        with tar.extractfile(member) as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)
        assert sha(target)==static['files'][static['library']]['sha256']
        receipt.append(dict(source=str(archive)+'::'+member.name,target=str(target),sha256=sha(target),bytes=target.stat().st_size))
    for link,target in {'libz.so.1':'libz.so.1.3','liblzma.so.5':'liblzma.so.5.4.5','libOSMesa.so.8':'libOSMesa.so.8.0.0','libOSMesa.so.6':'libOSMesa.so.8.0.0'}.items():
        (lib/link).symlink_to(target)
    files=[]
    for original,row in static['files'].items():
        candidate=lib/Path(original).name
        path=candidate if candidate.is_file() else Path(original)
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
        files.append(dict(original_path=original,mapped_path=str(path),**row))
    save(BASE/'LIBRARY_MAP.json',dict(version='CAN_LOCAL_LIBRARY_MAP_009',files=files,
        mapping_only=True,original_contract_unchanged=True,inputs=receipt,
        source_receipt_sha256=sha(source_report),archive_sha256=sha(archive)))
    integration=ROOT/'.runtime/act_eval_suffix_kaggle_20261026/integration001'
    env=clean_can_environment(integration/'runtime',Path(__file__).parent,os.environ)
    env['LD_LIBRARY_PATH']=str(lib)+':'+env['LD_LIBRARY_PATH']
    env['TMPDIR']=str(BASE)
    argv=[str(integration/'bootstrap_venv/bin/python'),'-B',str(Path(__file__).resolve()),'probe']
    completed=subprocess.run(argv,env=env,text=True,capture_output=True,timeout=60)
    save(REPORT/'EXECUTION.json',dict(argv=argv,LD_LIBRARY_PATH=env['LD_LIBRARY_PATH'],
        returncode=completed.returncode,stdout=completed.stdout,stderr=completed.stderr,
        new_library_payload_bytes=sum(row['bytes'] for row in receipt),
        free_after_bytes=shutil.disk_usage(BASE).free,script_sha256=sha(Path(__file__))))
    print(completed.stdout,end='');print(completed.stderr,end='',file=sys.stderr)
    if completed.returncode:raise SystemExit(completed.returncode)

if __name__=='__main__':
    probe() if sys.argv[1:] == ['probe'] else prepare()
