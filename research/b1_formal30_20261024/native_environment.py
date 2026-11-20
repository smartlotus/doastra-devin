"""Restore original B1 native wheels without replacing the training fsspec pin."""
from pathlib import Path
import ctypes.util
import sys
from .cold_start import command
from .runtime import prepare_child
from research.pusht_dataset192_cloud_20261022.common import unpack,sha
from research.pusht_formal_act_20261024.portable_unit.manifest import read,atomic,inside

def native_lock_without_fsspec(text):
    """Keep the already-installed training lock's2026.2.0; never edit either input lock."""
    import re
    lines=text.replace('\\\n',' ').splitlines();kept=[];removed=[]
    for line in lines:
        stripped=line.strip()
        if re.match(r'^fsspec(?:\[.*?\])?==',stripped,re.I):
            if not re.match(r'^fsspec==2026\.9\.0(?:\s|$)',stripped,re.I):raise ValueError('Unexpected native fsspec lock')
            removed.append(line)
        else:kept.append(line)
    if len(removed)!=1:raise ValueError('Expected exactly the conflicting native fsspec pin')
    return '\n'.join(kept)+'\n'


def restore(base,objects,boundary,inputs):
    """Before training qualification; caller binds inputs to the staged evidence."""
    base=Path(base).resolve();python=base/'venv/bin/python'
    native=inputs['native_environment'];supplement=inputs['native_psutil_supplement']
    if ((native['bytes'],native['sha256'])!=(34088960,'6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378')
            or (supplement['bytes'],supplement['sha256'])!=(163840,'ebc44f35ac2d8fe05df6cd0aa5d035fb8993a435e0d1632109626f447aec0932')):
        raise ValueError('Original native and psutil archives required')
    if sys.platform!='linux' or sys.version_info[:2]!=(3,13):raise ValueError('Original Linux cp313 required')
    for name,ref,cap in [('native_wheels',native,128*1024**2),('native_psutil',supplement,8*1024**2)]:
        prepare_child(boundary);archive=base/(name+'.tar')
        proof=objects.get(ref,archive,ref['bytes'])
        if archive.stat().st_size!=ref['bytes'] or sha(archive)!=ref['sha256']:raise ValueError('Native archive differs')
        atomic(base/(name.upper()+'_BYTE_RESTORE.json'),proof)
        unpack(archive,base/name,cap)
    wheels=base/'native_wheels'
    if sha(wheels/'manifest.json')!=inputs['native_environment_manifest_sha256']:raise ValueError('Native manifest differs')
    for row in read(wheels/'manifest.json')['assets']:
        path=inside(wheels,row['path'])
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Native member differs')
    check=[python,'-c',"import importlib.metadata as m; assert m.version('fsspec')=='2026.2.0'"]
    command(base,'VERIFY_BASE_FSSPEC',check,boundary)
    merged=base/'native_compatible.lock'
    with merged.open('x') as f:f.write(native_lock_without_fsspec((wheels/'requirements.lock').read_text()))
    command(base,'INSTALL_NATIVE_WHEELS',[sys.executable,'-m','pip','--python',python,'install',
        '--no-index','--no-deps','--require-hashes','--find-links',wheels,'-r',merged],boundary)
    command(base,'VERIFY_PRESERVED_FSSPEC',check,boundary)
    psutil_root=base/'native_psutil';lock=read(psutil_root/'LOCK.json');wheel=inside(psutil_root,lock['file'])
    if wheel.parent!=psutil_root or wheel.stat().st_size!=lock['bytes'] or sha(wheel)!=lock['sha256']:
        raise ValueError('Pinned psutil differs')
    command(base,'INSTALL_NATIVE_PSUTIL',[sys.executable,'-m','pip','--python',python,'install','--no-index','--no-deps',wheel],boundary)
    command(base,'PIP_CHECK_NATIVE',[sys.executable,'-m','pip','--python',python,'check'],boundary)
    if ctypes.util.find_library('OSMesa') is None:
        command(base,'OSMESA_INDEX',['apt-get','update','-qq'],boundary)
        command(base,'OSMESA_INSTALL',['apt-get','install','-y','--no-install-recommends','libosmesa6'],boundary)
    if ctypes.util.find_library('OSMesa') is None:raise ValueError('Actual OSMesa library unavailable')
    value=dict(status='NATIVE_WHEELS_RESTORED_NOT_QUALIFIED',native_calls=0,model_calls=0,
               original_fsspec='2026.2.0',release_eligible=False)
    atomic(base/'NATIVE_ENVIRONMENT_RESTORED.json',value)
    return value
