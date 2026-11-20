"""Build exact new launch008-compatible source and nonsecret recovery inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from . import remaining

HERE=Path(__file__).parent;ROOT=HERE.resolve().parents[3]
OLD=HERE.parent/'launch008_prefix_fix'
BASE=ROOT/'.runtime/mx_formal_v1/private/launch005/0a3bd903377247abb1376a0ea8309f4e/terminal_output_1793016840905191300'
def write(path,raw):
    with Path(path).open('xb') as f:f.write(raw)
def replace(raw,old,new):
    if raw.count(old)!=1:raise ValueError('Expected exact original expression '+old)
    return raw.replace(old,new)
def build():
    output=HERE/'source';output.mkdir(exist_ok=False)
    remaining.require_hash(BASE/'MX_FINAL.json',remaining.TERMINAL)
    remaining.require_hash(BASE/'sparse_read001/PARTIAL_READBACK.json',remaining.READBACK)
    receipt=remaining.read(BASE/'sparse_read001/PARTIAL_READBACK.json')
    selected=[('MX_FINAL.json',BASE/'MX_FINAL.json'),('sparse_read001/PARTIAL_READBACK.json',BASE/'sparse_read001/PARTIAL_READBACK.json')]
    for name,ref in receipt['members'].items():
        relative=remaining.relative(name);path=BASE/'sparse_read001/evidence/run'/relative
        remaining.require_hash(path,ref['sha256'])
        selected.append(('sparse_read001/evidence/'+name,path))
    with tarfile.open(output/'recovery_metadata.tar.bin','x') as archive:
        for name,path in sorted(selected):
            info=archive.gettarinfo(str(path),arcname=name);info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
            with path.open('rb') as inp:archive.addfile(info,inp)
    for name,path in [('packet010.tar.bin',OLD/'source/packet010.tar.bin'),('continuation002.py',OLD/'source/continuation002.py'),
                      ('runtime.py',HERE/'runtime.py'),('remaining.py',HERE/'remaining.py')]:
        with path.open('rb') as inp,(output/name).open('xb') as out:shutil.copyfileobj(inp,out)
    pins={n:remaining.sha(output/n) for n in ['recovery_metadata.tar.bin','runtime.py','remaining.py','packet010.tar.bin']}
    continuation=replace((HERE/'continuation.py').read_text(encoding='utf8'),'EXPECTED = {}', 'EXPECTED = '+repr(pins))
    compile(continuation,'continuation_remaining.py','exec');write(output/'continuation_remaining.py',continuation.encode())
    job=(OLD/'source/job.py').read_text(encoding='utf8')
    job=replace(job,"REVISION='ae1cf2b4136ac993d54310a66e166dbcf3d3757129df56d486239c82d04c7dc4'","REVISION="+repr(remaining.sha(output/'continuation_remaining.py')))
    job=replace(job,"settings=dict(cfg['settings_template'],preparation=", "settings=dict(cfg['settings_template'],provider_deadline_epoch=cfg['provider_deadline_epoch'],preparation=")
    compile(job,'job.py','exec');write(output/'job.py',job.encode())
    names={p.name:remaining.sha(p) for p in output.iterdir() if p.is_file()}
    launch=(OLD/'launch.py').read_text(encoding='utf8');start=launch.index('    names={');end=launch.index('\n    if set(source',start)
    launch=launch[:start]+'    names='+repr(names)+launch[end:]
    launch=launch.replace("base+'/continuation008.py'","base+'/continuation_remaining.py'")
    launch=launch.replace('Exact prospective source packet008 required','Exact prospective remaining-evaluation source required')
    compile(launch,'launch.py','exec');write(HERE/'launch.py',launch.encode())
    manifest=dict(schema='mx008.remaining-eval.source002',files={n:dict(sha256=h,bytes=(output/n).stat().st_size) for n,h in names.items()},
        metadata_members=len(selected),credential_files=0,new_updates=0,new_episodes_max=22,provider_seconds=4800,
        prior008_closed=True,scientific_caps_inherited=True,launch_sha256=remaining.sha(HERE/'launch.py'))
    write(HERE/'SOURCE_PACKET.json',(json.dumps(manifest,indent=2)+'\n').encode())
    return manifest
if __name__=='__main__':print(json.dumps(build(),indent=2))
