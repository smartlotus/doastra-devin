"""One frozen A/B/C construction diagnostic. Never steps or renders."""
from contextlib import ExitStack
from pathlib import Path
import argparse
import functools
import gc
import hashlib
import json
import os
import random
import resource
import signal
import sys
import time

from extensions.can_r2.fault_trace import FaultTrace
from extensions.can_r2.native_accounting import NativeCalls,function_hooks


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def association(obj):
    # Only Python dictionaries and identity, never native array properties.
    fields=vars(obj);sim=fields.get('sim')
    if sim is None:return dict(sim=None,model=None,data=None)
    s=vars(sim);model=vars(s['model']).get('_model') if s.get('model') is not None else None
    data=vars(s['data']).get('_data') if s.get('data') is not None else None
    return dict(sim=id(sim),model=id(model) if model is not None else None,data=id(data) if data is not None else None,
                identity_scope='Within this PID/start_ticks only; not cross-process state equality')


def main(base,mode):
    base=Path(base);c=json.loads((base/'NATIVE_CONTRACT.json').read_text())
    if sha(base/'NATIVE_CONTRACT.json')!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256'):raise ValueError('External frozen contract anchor required')
    if c['job']!='CAN_CONSTRUCTION_CRASH_DIAGNOSTIC_V1' or mode not in ['A','B','C']:raise ValueError('New diagnostic identity and fixed mode required')
    if not (base/'ENVIRONMENT_RESTORED.json').exists() or not (base/'STORAGE_PROBE.json').exists():raise ValueError('Actual restored environment and currentVM storage required')
    if json.loads((base/'STORAGE_PROBE.json').read_text()).get('status')!='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS':raise ValueError('Current VM provider storage admission required')
    for rel,h in c['source_files'].items():
        if sha(base/'source'/rel)!=h:raise ValueError('Frozen diagnostic source differs')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_AS,(c['child_address_space_bytes'],c['child_address_space_bytes']))
    resource.setrlimit(resource.RLIMIT_CPU,(65,65));resource.setrlimit(resource.RLIMIT_FSIZE,(c['output_bytes'],c['output_bytes']))
    out=base/'conditions'/mode;out.mkdir(parents=True,exist_ok=False)
    counter=None;stack=ExitStack();env=None;started=time.monotonic();counts=dict(make=0,reset_from_xml=0)
    trace=FaultTrace(out,max_events=512,condition=mode,ledger=lambda:counter.state['last_committed_transaction_id'] if counter is not None else None)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(TimeoutError('Diagnostic supervisor termination')))
    signal.signal(signal.SIGINT,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    import faulthandler
    faulthandler.register(signal.SIGUSR1,file=trace.fault_fd,all_threads=True,chain=False)
    def guard():
        if (base/'STOP').exists() or time.monotonic()-started>60 or time.time()>c['stop_new_native_epoch']:
            raise TimeoutError('Finite construction diagnostic boundary')
    def phase(label,function,*args,**kwargs):guard();return trace.call(label,function,*args,**kwargs)
    result={}
    try:
        trace.event('IMPORT_NATIVE','ENTER')
        import numpy as np
        import mujoco as mj
        from OpenGL import osmesa
        from extensions.can_r2.prerequisite_worker import canonical_xml
        restored=json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
        library=Path(restored['library_map'][c['original_osmesa_library_path']]).resolve()
        mapped={str(Path(line.split(None,5)[-1].strip()).resolve()) for line in Path('/proc/self/maps').read_text().splitlines() if 'libOSMesa.so' in line and '/' in line}
        if mapped!={str(library)} or sha(library)!=c['osmesa_library_sha256']:raise ValueError('Actual loaded native library differs')
        trace.event('IMPORT_NATIVE','RETURN')
        if mode!='A':
            caps=dict(c['module_caps'])
            if mode=='C':caps.update(c['class_caps'])
            counter=NativeCalls(out,caps,c['owner'],output_bytes=c['output_bytes'],ledger_bytes=4*1024**2,free_floor_bytes=c['disk_floor_bytes'])
            original_call=counter.call
            def bounded(*args,**kwargs):guard();return original_call(*args,**kwargs)
            counter.call=bounded
            specs=[(mj,name,key,'module') for name,key in c['module_hooks'].items()]
            if mode=='C':
                specs += [(mj.MjModel,'from_xml_string','model_factory','static'),(mj.MjModel,'from_xml_path','model_factory','static'),
                          (mj.MjData,'__init__','data_factory','method'),(mj.MjrContext,'__init__','mjr_context','method'),
                          (mj.MjvScene,'__init__','scene_factory','method'),(osmesa,'OSMesaCreateContextExt','gl_context','module')]
            stack.enter_context(function_hooks(counter,specs))
        callback_count=0
        for name in sorted(n for n in dir(mj) if n.startswith('get_mjcb_')):
            value=counter.call('callback_query',getattr(mj,name)) if counter is not None else getattr(mj,name)()
            if value is not None:raise ValueError('Unexpected native Python callback')
            callback_count+=1
        trace.event('CALLBACKS','VERIFIED',queries=callback_count)
        # Module imports and all Python-stage wrappers are identical in A/B/C.
        trace.event('IMPORT_ROBOSUITE','ENTER')
        import robosuite as rs
        from robosuite.environments.base import MujocoEnv
        from robosuite.controllers.parts.controller import Controller
        trace.event('IMPORT_ROBOSUITE','RETURN')
        for cls,name in [(MujocoEnv,'close'),(MujocoEnv,'_initialize_sim'),(MujocoEnv,'reset'),(MujocoEnv,'_reset_internal'),(Controller,'update')]:
            original=getattr(cls,name)
            def factory(original,label):
                @functools.wraps(original)
                def wrapped(self,*args,**kwargs):
                    return phase(label,original,self,*args,_trace_context=lambda:association(self),**kwargs)
                return wrapped
            setattr(cls,name,factory(original,cls.__name__+'.'+name))
            stack.callback(setattr,cls,name,original)
        args=json.loads((base/'inputs/env_args.json').read_text())['env_kwargs']
        args.update(has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,hard_reset=False)
        np.random.seed(c['engineering_seed']);random.seed(c['engineering_seed'])
        xml=canonical_xml((base/'inputs/demo_1/MODEL_ORIGINAL.xml').read_text(),Path(rs.__file__).parent/'models/assets',c['assets'])
        counts['make']+=1;env=phase('MAKE',rs.make,'PickPlaceCan',**args)
        phase('SET_BASE_RNG',lambda:(setattr(env,'seed',c['engineering_seed']),setattr(env,'rng',np.random.default_rng(c['engineering_seed']))))
        counts['reset_from_xml']+=1
        phase('RESET_FROM_XML',env.reset_from_xml_string,xml,_trace_context=lambda:association(env))
        result=dict(status='CONSTRUCTION_CONDITION_REACHED_AFTER_RESET',mode=mode,high_level_calls=counts,
                    native_counter_status='UNINSTRUMENTED_BY_DESIGN' if mode=='A' else ('MODULE_APIS_ONLY_CONSTRUCTORS_UNOBSERVED' if mode=='B' else 'DECLARED_MODULE_AND_NATIVE_CLASS_HOOKS'),
                    native_counts=counter.state if counter is not None else None,
                    uninstrumented_calls='UNKNOWN_NOT_ZERO',physics='NO_STEP_CALL_IN_FROZEN_DIAGNOSTIC_PATH',render='NO_RENDER_OR_CONTEXT_IN_FROZEN_PATH',student='NOT_MEASURED')
    except BaseException as exc:
        result=dict(status='CONSTRUCTION_CONDITION_PYTHON_ERROR',mode=mode,error_type=type(exc).__name__,error=str(exc),high_level_calls=counts,native_counts=counter.state if counter is not None else None)
    finally:
        cleanup=[]
        try:trace.call('RESTORE_WRAPPERS',stack.close)
        except BaseException as exc:cleanup.append(repr(exc))
        if env is not None:
            try:trace.call('EXPLICIT_CLOSE',env.close,_trace_context=lambda:association(env))
            except BaseException as exc:cleanup.append(repr(exc))
        env=None
        try:trace.call('FINAL_GC',gc.collect)
        except BaseException as exc:cleanup.append(repr(exc))
        if counter is not None:
            result['native_counts']=counter.state;counter.close()
        if cleanup:result['status']='CONSTRUCTION_CONDITION_CLEANUP_ERROR'
        result.update(cleanup_errors=cleanup,epoch=time.time(),elapsed_seconds=time.monotonic()-started,maximum_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if result.get('status')=='CONSTRUCTION_CONDITION_REACHED_AFTER_RESET':result['status']='CONSTRUCTION_CONDITION_PASS'
        trace.event('RESULT','WRITTEN',result_status=result['status'])
        with (out/'RESULT.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
        # Keep the fatal fd alive through interpreter finalization; OS owns its
        # final close. A late crash still prevents parent-level PASS admission.
        trace.stages.close()
    print(json.dumps(dict(status=result['status'],mode=mode)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('mode',choices=['A','B','C']);a=p.parse_args();main(a.base,a.mode)
