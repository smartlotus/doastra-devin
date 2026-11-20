"""Process-local PyOpenGL platform selection, using the real pinned library."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PLUGIN_PATH='extensions.can_r2.scoped_osmesa_platform_v1.LocalOSMesaPlatform'
CONFIG=None


def global_symbols():
    process=ctypes.CDLL(None)
    result={}
    for name in ['OSMesaGetCurrentContext','OSMesaCreateContextExt','LLVMContextCreate']:
        try:result[name]=ctypes.cast(getattr(process,name),ctypes.c_void_p).value
        except AttributeError:result[name]=None
    return result


def mapped_osmesa():
    return {str(Path(line.split(None,5)[-1].strip()).resolve()) for line in Path('/proc/self/maps').read_text().splitlines() if 'libOSMesa.so' in line and '/' in line}


def configure(library,expected_sha,folder,*,max_observations):
    global CONFIG
    if type(max_observations) is not int or max_observations<1:raise ValueError('Finite positive scope observation count required')
    library=Path(library).resolve();folder=Path(folder)
    if hashlib.sha256(library.read_bytes()).hexdigest()!=expected_sha:raise ValueError('Exact unchanged OSMesa library required')
    if mapped_osmesa() or any(v for k,v in global_symbols().items() if k.startswith('OSMesa')):raise ValueError('Fresh process already contains OSMesa; locality comparison invalid')
    CONFIG=dict(library=library,sha256=expected_sha,folder=folder,events=0,max_observations=max_observations)
    with (folder/'LOCALITY_SCOPE.json').open('x') as f:json.dump(dict(max_observations=max_observations,library_sha256=expected_sha,policy='Scope-derived finite observation count, not a native-work allowance'),f);f.flush();os.fsync(f.fileno())


def record(stage,**fields):
    if CONFIG is None:raise ValueError('C3 library policy must be configured first')
    CONFIG['events']+=1
    if CONFIG['events']>CONFIG['max_observations']:
        with (CONFIG['folder']/(str(CONFIG['events']).zfill(2)+'_BUDGET_REFUSAL.json')).open('x') as f:
            json.dump(dict(stage=stage,attempted_observation=CONFIG['events'],maximum=CONFIG['max_observations'],status='LOADER_OBSERVATION_BUDGET_EXCEEDED',native_work_not_replayed=True),f);f.flush();os.fsync(f.fileno())
        raise ValueError('Scope loader observation budget exceeded')
    raw=Path('/proc/self/maps').read_text();name=str(CONFIG['events']).zfill(2)+'_'+stage+'_maps.txt'
    with (CONFIG['folder']/name).open('x') as snapshot:snapshot.write(raw)
    value=dict(stage=stage,map_file=name,epoch=time.time(),pid=os.getpid(),global_symbol_addresses=global_symbols(),mapped_osmesa=sorted(mapped_osmesa()),**fields)
    with (CONFIG['folder']/'LOCALITY.jsonl').open('ab',buffering=0) as f:f.write((json.dumps(value)+'\n').encode());os.fsync(f.fileno())
    return value


def verify_local(stage,**fields):
    value=record(stage,**fields)
    if set(value['mapped_osmesa'])!={str(CONFIG['library'])}:raise ValueError('Actual loaded OSMesa path differs')
    if any(v for k,v in value['global_symbol_addresses'].items() if k.startswith('OSMesa')):raise ValueError('OSMesa became globally visible; C3 comparison invalid')
    return value


def select_platform():
    # OpenGL.platform imports its plugin and binds GL during module import.
    # Configure the supported plugin registry BEFORE that module is loaded.
    if 'OpenGL.platform' in sys.modules:raise ValueError('Too late to select local OSMesa platform')
    import OpenGL
    if 'OpenGL.platform' in sys.modules:raise ValueError('OpenGL top-level unexpectedly loaded platform')
    from OpenGL.plugins import PlatformPlugin
    matches=[p for p in PlatformPlugin.all() if p.name=='osmesa']
    if len(matches)!=1 or matches[0].import_path!='OpenGL.platform.osmesa.OSMesaPlatform':raise ValueError('Pinned original OSMesa plugin differs')
    matches[0].import_path=PLUGIN_PATH
    if PlatformPlugin.match(('osmesa',)).import_path!=PLUGIN_PATH:raise ValueError('Local plugin selection did not take effect')
    record('PLUGIN_SELECTED',plugin_path=PLUGIN_PATH)


def load_math_library():
    record('LOCAL_MATH_LOAD_ENTER',requested_mode=int(ctypes.RTLD_LOCAL))
    dll=ctypes.CDLL(str(CONFIG['library']),mode=ctypes.RTLD_LOCAL)
    verify_local('LOCAL_MATH_LOAD_RETURN',requested_mode=int(ctypes.RTLD_LOCAL),actual_dll_name=str(dll._name))
    return dll
