"""Observe original process handles and return original formal36 evidence."""
from pathlib import Path
import time
from research.act_time_20261021.formal_contract import read,file_sha
from research.act_time_20261021.formal_ledger import durable_new
from .readback import inspect


def dispatch(runtime,remote,execution,run,private):
    run=Path(run);private=Path(private)
    durable_new(run/'COMPUTE_DISPATCH_INTENT.json',dict(execution=execution,
        episodes=36,optimizer_updates=0,replay_allowed=False))
    code=('import os,subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(remote)+')\n'
        'log=(b/"outer_stdout.log").open("xb")\n'
        'p=subprocess.Popen([sys.executable,"-B","-m","research.act_time_formal_archive_20261024.outer_launcher",'
        '"--base",str(b)],cwd=b,env=dict(os.environ,PYTHONPATH=str(b),PYTHONDONTWRITEBYTECODE="1"),'
        'stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)')
    try:
        outputs=runtime.execute_code(code,timeout=60)
        durable_new(private/'DISPATCH_OUTPUTS.json',dict(outputs=outputs))
        if any(v.get('output_type')=='error' for v in outputs):raise RuntimeError('Dispatch returned error')
    except Exception as error:
        durable_new(run/'DISPATCH_RETURN_UNKNOWN.json',dict(error_type=type(error).__name__,reexec=False))


def observe(client,tick,remote,execution,run,private,wait):
    run=Path(run);private=Path(private);sequence=0;terminal_since=None
    names=('OUTER_INTENT.json','OUTER_CHILD.json','OUTER_EXIT.json','OUTER_NOT_DISPATCHED.json',
           'CLOUD_FINAL.json','CLOUD_FAILURE.json','WORKER_EXIT.json','BOOTSTRAP_READY.json')
    while True:
        sequence+=1;seen={};errors=[]
        stopping=(run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()
        if terminal_since is None and ((run/'OUTER_EXIT.json').exists() or (run/'OUTER_NOT_DISPATCHED.json').exists()):
            terminal_since=time.monotonic()
        if not stopping and terminal_since is None:
            try:tick(sequence)
            except FileNotFoundError:pass
            except Exception as error:
                durable_new(run/'ACCESS_SERVICE_FAILED.json',dict(error_type=type(error).__name__))
                (run/'STOP').touch(exist_ok=True);stopping=True
        for name in names:
            try:
                path=private/('OBS_'+str(sequence)+'_'+name);client.download(remote+'/'+name,str(path));seen[name]=read(path)
                if name=='WORKER_EXIT.json':
                    original=run/'WORKER_EXIT.original.json'
                    if original.exists():
                        if file_sha(original)!=file_sha(path):raise ValueError('Original child exit bytes changed')
                    else:
                        with original.open('xb') as out:out.write(path.read_bytes())
            except Exception as error:errors.append(dict(operation=name,error_type=type(error).__name__))
        durable_new(run/('OBSERVATION_'+str(sequence)+'.json'),dict(files=seen,errors=errors,epoch=time.time(),worker_failure_inferred=False))
        for name in ('OUTER_INTENT.json','OUTER_CHILD.json','OUTER_EXIT.json','OUTER_NOT_DISPATCHED.json'):
            if name in seen and seen[name].get('execution')!=execution:raise ValueError('Foreign outer identity')
        for name,value in seen.items():
            target=run/name
            if target.exists():
                if read(target)!=value:raise ValueError('Immutable cloud evidence changed')
            else:durable_new(target,value)
        terminal=(run/'OUTER_EXIT.json').exists() or (run/'OUTER_NOT_DISPATCHED.json').exists()
        if terminal:
            terminal_since=terminal_since or time.monotonic()
            if ((run/'OUTER_NOT_DISPATCHED.json').exists() and (run/'OUTER_INTENT.json').exists()
                    or (run/'OUTER_CHILD.json').exists() and (run/'OUTER_EXIT.json').exists()
                    and ((run/'CLOUD_FINAL.json').exists() and (run/'WORKER_EXIT.json').exists()
                         or (run/'CLOUD_FAILURE.json').exists())):return seen
            if time.monotonic()-terminal_since>120:
                raise RuntimeError('Closed process evidence retrieval incomplete; original VM retained')
        if stopping and terminal_since is None and not (run/'STOP_UPLOADED.json').exists():
            stop=private/'STOP';stop.touch(exist_ok=True);client.upload(str(stop),remote+'/STOP')
            durable_new(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
        wait(15)


def collect(run,private,execution,plan,drive):
    run=Path(run);private=Path(private)
    outer=read(run/'OUTER_CHILD.json');ended=read(run/'OUTER_EXIT.json')
    if (outer['execution']!=execution or ended['execution']!=execution
            or outer['child']!=ended['child'] or ended.get('stdout_closed') is not True
            or ended.get('exit_code')!=0 or outer['process_group']!=outer['child']['pid']):
        raise ValueError('Original outer process did not close normally')
    final=read(run/'CLOUD_FINAL.json');worker=read(run/'WORKER_EXIT.json')
    if file_sha(run/'WORKER_EXIT.original.json')!=final['worker_exit_sha256']:
        raise ValueError('Original child exit receipt bytes differ')
    if read(run/'WORKER_EXIT.original.json')!=worker:raise ValueError('Child exit projection differs')
    if worker.get('child')!=final.get('child') or worker.get('exit_code')!=0 or worker.get('stdout_closed') is not True:
        raise ValueError('Original scientific child closure differs')
    if worker['child']['boot_id']!=execution['boot_id']:raise ValueError('Scientific child VM boot differs')
    expected=dict(task_id='ACT-TIME-FORMAL36-001',owner_thread=plan['scientific_owner_thread'],
        endpoint=execution['endpoint'],notebook_uuid=execution['notebook_uuid'],
        contract_sha256=plan['expected_restored_contract']['sha256'])
    if final.get('execution_owner_thread')!=execution['execution_owner_thread']:
        raise ValueError('Current executor differs')
    ref=final['artifact'];archive=private/'FORMAL_ARTIFACT.tar'
    with archive.open('xb') as out:count=drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],out)
    if count!=ref['bytes']:raise ValueError('Independent archive readback incomplete')
    result=inspect(archive,run/'RETURNED',final,dict(worker,**expected),expected,plan['expected_restored_contract'])
    durable_new(run/'RAW_ACCEPTANCE.json',dict(result,execution=execution))
    return result
