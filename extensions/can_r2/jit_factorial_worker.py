"""One fresh pure-math cold-JIT cell; never imports robotics or creates GL."""
import ast
import ctypes
import faulthandler
import hashlib
import importlib.abc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import types


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def extract_math(source,namespace):
    tree=ast.parse(source)
    matches=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='mat2quat']
    if len(matches)!=1:raise ValueError('Exact unique mathematical function required')
    node=matches[0]
    if len(node.decorator_list)!=1 or ast.unparse(node.decorator_list[0])!='jit_decorator':raise ValueError('Original decorator differs')
    node.decorator_list=[]
    loaded={n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
    assigned={a.arg for a in node.args.args}|{n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    if loaded-assigned!={'np'}:raise ValueError('Unexpected pure-function dependency')
    return node


def mapped_libraries():
    raw=Path('/proc/self/maps').read_text()
    paths=sorted({line.split(None,5)[-1].strip().removesuffix(' (deleted)') for line in raw.splitlines() if '/' in line})
    relevant=[p for p in paths if any(x in p.lower() for x in ['osmesa','llvm','openblas'])]
    return raw,relevant


def factor_valid(paths,present,expected):
    actual={str(Path(p).resolve()) for p in paths if 'osmesa' in p.lower()}
    return actual==({str(Path(expected).resolve())} if present else set())


class NoRoboticsImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'mujoco','robosuite','OpenGL'}:
            raise ImportError('Forbidden robotics/GL Python import in pure math diagnostic')
        return None


def main(base,label):
    import resource
    base=Path(base);raw=(base/'NATIVE_CONTRACT.json').read_bytes();c=json.loads(raw)
    if hashlib.sha256(raw).hexdigest()!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256') or c['job']!='CAN_C2_JIT_FACTORIAL_V1':raise ValueError('Exact new C2 contract required')
    cell=next(x for x in c['cells'] if x['label']==label)
    folder=base/'conditions'/label;folder.mkdir(parents=True,exist_ok=False)
    fault=os.open(folder/'FATAL_PYTHON_STACK.txt',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    faulthandler.enable(file=fault,all_threads=True)
    faulthandler.register(signal.SIGUSR1,file=fault,all_threads=True,chain=False)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(65,65))
    resource.setrlimit(resource.RLIMIT_FSIZE,(c['output_bytes'],c['output_bytes']))
    inherited_as=resource.getrlimit(resource.RLIMIT_AS)
    if inherited_as!=(resource.RLIM_INFINITY,resource.RLIM_INFINITY):raise ValueError('Inherited finite AS would invalidate factorial no-limit cell')
    if cell['limit_as']:resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    sys.meta_path.insert(0,NoRoboticsImports());random.seed(c['engineering_seed'])
    events=(folder/'EVENTS.jsonl').open('xb',buffering=0)
    def emit(stage,**extra):
        maps,paths=mapped_libraries();(folder/(stage+'_maps.txt')).write_text(maps)
        row=dict(epoch=time.time(),pid=os.getpid(),stage=stage,cell=cell,loaded_relevant=paths,actual_rlimit_as=resource.getrlimit(resource.RLIMIT_AS),**extra)
        events.write((json.dumps(row)+'\n').encode());os.fsync(events.fileno())
        return paths
    emit('START')
    restored=json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
    library=Path(restored['library_map'][c['original_osmesa_library_path']]).resolve()
    if digest(library)!=c['osmesa_library_sha256']:raise ValueError('Pinned OSMesa file differs')
    import numpy as np
    np.random.seed(c['engineering_seed'])
    # Exactly the loader mode used by pinned PyOpenGL ctypesloader.loadLibrary.
    handle=ctypes.CDLL(str(library),mode=ctypes.RTLD_GLOBAL) if cell['osmesa'] else None
    paths=emit('FACTOR_APPLIED',osmesa_load_api='ctypes.CDLL RTLD_GLOBAL' if handle else 'NONE')
    if not factor_valid(paths,cell['osmesa'],library):raise ValueError('Actual OSMesa factor state unqualified')
    import numba
    import llvmlite
    from llvmlite import binding as llvm
    site=Path(importlib.metadata.distribution('robosuite').locate_file(''))
    source_path=site/'robosuite/utils/transform_utils.py'
    if digest(source_path)!=c['math_source_sha256']:raise ValueError('Installed exact mathematical source drift')
    source=source_path.read_text()
    node=extract_math(source,None)
    function_text='\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])+'\n'
    if hashlib.sha256(function_text.encode()).hexdigest()!=c['math_function_sha256']:raise ValueError('Mathematical function source differs')
    module=types.ModuleType('can_jit_fixture');module.__file__=str(source_path);module.np=np;sys.modules[module.__name__]=module
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source_path),'exec'),module.__dict__)
    matrix=np.asarray(c['matrix'],dtype=np.float64,order='C')
    if hashlib.sha256(matrix.tobytes()).hexdigest()!=c['matrix_f64le_sha256'] or matrix.dtype.str!='<f8':raise ValueError('Exact dtype/layout/input differs')
    before=matrix.tobytes();reference=module.mat2quat(matrix.copy())
    analytic=np.asarray(c['analytic_quaternion'],dtype=np.float64)
    tolerance=c['quaternion_atol']
    if not np.allclose(reference,analytic,rtol=0,atol=tolerance):raise ValueError('Frozen Python/NumPy/analytic reference mismatch')
    function=numba.jit(nopython=True,cache=True)(module.mat2quat)
    if function.signatures:raise ValueError('Expected a cold uncompiled function')
    paths=emit('BEFORE_COLD_JIT',versions={k:importlib.metadata.version(k) for k in ['numpy','numba','llvmlite','scipy','robosuite']},llvm_version=list(llvm.llvm_version_info),reference=reference.tolist(),reference_dtype=str(reference.dtype),input_dtype=str(matrix.dtype),input_sha256=hashlib.sha256(before).hexdigest(),cache_contents=[p.name for p in Path(os.environ['NUMBA_CACHE_DIR']).rglob('*') if p.is_file()])
    if not factor_valid(paths,cell['osmesa'],library):raise ValueError('OSMesa factor changed before cold JIT')
    started=time.monotonic();actual=function(matrix);elapsed=time.monotonic()-started
    paths=emit('AFTER_COLD_JIT',compile_and_call_seconds=elapsed,actual=actual.tolist(),signatures=[str(x) for x in function.signatures])
    if not factor_valid(paths,cell['osmesa'],library):raise ValueError('OSMesa factor changed during JIT')
    if before!=matrix.tobytes() or not np.allclose(actual,reference,rtol=0,atol=tolerance) or not np.allclose(actual,analytic,rtol=0,atol=tolerance):raise ValueError('JIT/reference mismatch or input mutation')
    if any(k.split('.')[0] in {'mujoco','robosuite','OpenGL'} for k in sys.modules):raise ValueError('Forbidden module was loaded')
    with (folder/'RESULT.json').open('x') as f:json.dump(dict(status='PURE_MATH_CELL_PASS',cell=cell,reference=reference.tolist(),actual=actual.tolist(),atol=tolerance,seconds=elapsed,osmesa_factor_verified=True,robotics_imported=False),f,indent=2);f.flush();os.fsync(f.fileno())
    # Fault descriptor intentionally remains open through interpreter teardown.


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
