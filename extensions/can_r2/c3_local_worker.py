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


def math_case(base,label):
    import resource
    base=Path(base);raw=(base/'NATIVE_CONTRACT.json').read_bytes();c=json.loads(raw)
    if hashlib.sha256(raw).hexdigest()!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256') or c['job']!='CAN_C3_RTLD_LOCAL_V1':raise ValueError('Exact new C3 contract required')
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
    from extensions.can_r2 import c3_local_loader as local
    local.configure(library,c['osmesa_library_sha256'],folder)
    handle=local.load_math_library()
    paths=emit('FACTOR_APPLIED',osmesa_load_api='ctypes.CDLL RTLD_LOCAL')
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
    local.verify_local('BEFORE_JIT_NAMESPACE')
    started=time.monotonic();actual=function(matrix);elapsed=time.monotonic()-started
    local.verify_local('AFTER_JIT_NAMESPACE')
    paths=emit('AFTER_COLD_JIT',compile_and_call_seconds=elapsed,actual=actual.tolist(),signatures=[str(x) for x in function.signatures])
    if not factor_valid(paths,cell['osmesa'],library):raise ValueError('OSMesa factor changed during JIT')
    if before!=matrix.tobytes() or not np.allclose(actual,reference,rtol=0,atol=tolerance) or not np.allclose(actual,analytic,rtol=0,atol=tolerance):raise ValueError('JIT/reference mismatch or input mutation')
    if any(k.split('.')[0] in {'mujoco','robosuite','OpenGL'} for k in sys.modules):raise ValueError('Forbidden module was loaded')
    with (folder/'RESULT.json').open('x') as f:json.dump(dict(status='C3_LOCAL_MATH_PASS',cell=cell,reference=reference.tolist(),actual=actual.tolist(),atol=tolerance,seconds=elapsed,osmesa_factor_verified=True,robotics_imported=False),f,indent=2);f.flush();os.fsync(f.fileno())
    # Fault descriptor intentionally remains open through interpreter teardown.


def make_case(base,label):
    import resource
    import gc
    import functools
    from contextlib import ExitStack
    from extensions.can_r2.fault_trace import FaultTrace
    from extensions.can_r2 import c3_local_loader as local
    base=Path(base);raw=(base/'NATIVE_CONTRACT.json').read_bytes();c=json.loads(raw)
    if hashlib.sha256(raw).hexdigest()!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256') or c['job']!='CAN_C3_RTLD_LOCAL_V1' or label!='LOCAL_MAKE':raise ValueError('Exact C3 make-only scope required')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(65,65));resource.setrlimit(resource.RLIMIT_FSIZE,(c['output_bytes'],c['output_bytes']))
    folder=base/'conditions'/label;folder.mkdir(parents=True,exist_ok=False)
    trace=FaultTrace(folder,max_events=128,condition=label)
    faulthandler.register(signal.SIGUSR1,file=trace.fault_fd,all_threads=True,chain=False)
    stack=ExitStack();env=None;cleanup=[];counts=dict(make=0,explicit_close=0,explicit_xml_reset=0,explicit_step=0,explicit_render=0)
    result=dict(status='C3_MAKE_NOT_COMPLETED')
    restored=json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
    library=Path(restored['library_map'][c['original_osmesa_library_path']]).resolve()
    def association(obj):
        sim=vars(obj).get('sim')
        if sim is None:return dict(sim=None,model=None,data=None)
        fields=vars(sim);model=vars(fields['model']).get('_model') if fields.get('model') is not None else None;data=vars(fields['data']).get('_data') if fields.get('data') is not None else None
        return dict(sim=id(sim),model=id(model) if model is not None else None,data=id(data) if data is not None else None,identity_scope='ThisPIDonly;notstateorvalidityproof')
    try:
        local.configure(library,c['osmesa_library_sha256'],folder)
        local.select_platform()
        trace.event('IMPORT_REAL_BINDINGS','ENTER')
        import numpy as np
        import mujoco
        from OpenGL import platform
        if type(platform.PLATFORM).__module__!='extensions.can_r2.c3_osmesa_platform' or type(platform.PLATFORM).__name__!='LocalOSMesaPlatform':raise ValueError('Actual local platform was not selected')
        local.verify_local('AFTER_REAL_BINDINGS',platform_module=type(platform.PLATFORM).__module__)
        import robosuite as rs
        from robosuite.environments.base import MujocoEnv
        from robosuite.controllers.parts.controller import Controller
        local.verify_local('AFTER_ROBOSUITE_IMPORT')
        trace.event('IMPORT_REAL_BINDINGS','RETURN')
        for cls,name in [(MujocoEnv,'close'),(MujocoEnv,'_initialize_sim'),(MujocoEnv,'reset'),(MujocoEnv,'_reset_internal'),(Controller,'update')]:
            original=getattr(cls,name)
            def factory(fn,title):
                @functools.wraps(fn)
                def observed(self,*args,**kwargs):
                    return trace.call(title,fn,self,*args,_trace_context=lambda:association(self),**kwargs)
                return observed
            setattr(cls,name,factory(original,cls.__name__+'.'+name));stack.callback(setattr,cls,name,original)
        args=json.loads((base/'inputs/env_args.json').read_text())['env_kwargs']
        args.update(has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,hard_reset=False)
        np.random.seed(c['engineering_seed']);random.seed(c['engineering_seed'])
        local.verify_local('BEFORE_MAKE')
        counts['make']+=1;env=trace.call('MAKE',rs.make,'PickPlaceCan',**args)
        local.verify_local('AFTER_MAKE')
        result=dict(status='C3_MAKE_RETURNED',seed=c['engineering_seed'],env_kwargs_sha256=hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest(),native_counts='UNOBSERVED_NOT_ZERO;realmodel/data/internalinitializationallowed',native_API_hooks=False)
    except BaseException as exc:
        result=dict(status='C3_LOCAL_MAKE_ERROR_OR_UNQUALIFIED',error_type=type(exc).__name__,error=str(exc))
    finally:
        try:trace.call('RESTORE_COMMON_OBSERVERS',stack.close)
        except BaseException as exc:cleanup.append(str(exc))
        if env is not None:
            counts['explicit_close']+=1
            try:trace.call('EXPLICIT_CLOSE',env.close,_trace_context=lambda:association(env))
            except BaseException as exc:cleanup.append(str(exc))
        env=None
        try:
            trace.call('FINAL_GC',gc.collect)
            if local.CONFIG is not None and local.mapped_osmesa():local.verify_local('AFTER_CLOSE_GC')
        except BaseException as exc:cleanup.append(str(exc))
        if result['status']=='C3_MAKE_RETURNED' and counts['make']==counts['explicit_close']==1 and not cleanup:result['status']='C3_LOCAL_MAKE_CLOSE_PASS'
        elif cleanup:result['status']='C3_LOCAL_CLEANUP_ERROR_OR_UNQUALIFIED'
        result.update(high_level_calls=counts,cleanup_errors=cleanup,normal_process_exit_required=True)
        with (folder/'RESULT.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
        trace.stages.close()


if __name__=='__main__':
    if sys.argv[2]=='LOCAL_MATH':math_case(sys.argv[1],sys.argv[2])
    elif sys.argv[2]=='LOCAL_MAKE':make_case(sys.argv[1],sys.argv[2])
    else:raise ValueError('Only the two frozen C3 child labels are allowed')


