"""Restore inputs once, then supervise the unchanged registered formal36 job."""
from pathlib import Path
import argparse
import os
from research.act_time_20261021.formal_contract import read,file_sha
from research.act_time_20261021.formal_ledger import durable_new
from research.pusht_formal_eval_20261024.process import dispatch,identity
from .bootstrap import execute,validate_vm


def restored_python(base, value):
    """Keep the venv entrypoint: resolving its executable loses sys.prefix."""
    base=Path(base).resolve()
    venv=base/'joint_environment/venv'
    python=Path(value)
    if python!=venv/'bin/python' or venv.resolve()!=venv:
        raise ValueError('Expected the restored joint venv Python entrypoint')
    if not (venv/'pyvenv.cfg').is_file() or not python.is_file():
        raise ValueError('Restored joint venv Python is missing')
    return python


def run(base):
    base=Path(base).resolve();execution=read(base/'EXECUTION.json')
    validate_vm(base,execution)
    plan=read(base/'COLD_PLAN.json')
    expected=dict(task_id='ACT-TIME-FORMAL36-001',owner_thread=plan['scientific_owner_thread'],
        endpoint=execution['endpoint'],notebook_uuid=execution['notebook_uuid'],
        contract_sha256=plan['expected_restored_contract']['sha256'])
    dispatched=False
    try:
        job=execute(base,plan,execution)
        ready=read(base/'BOOTSTRAP_READY.json')
        if ready['execution']!=execution or ready['job_sha256']!=file_sha(base/'SCIENTIFIC_JOB.json'):
            raise ValueError('Bound scientific job changed')
        python=restored_python(base,ready['python'])
        if ready['environment']['status']!='JOINT_OFFLINE_ENVIRONMENT_RESTORED_NOT_NATIVE_QUALIFIED':
            raise ValueError('Actual joint environment restoration required')
        environment=dict(os.environ)
        environment.update(PYTHONPATH=str(base),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
            HF_HUB_OFFLINE='1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        # Existing dispatcher writes durable INTENT before Popen and never retries it.
        dispatched=True
        child,code=dispatch([str(python),'-B','-m','research.act_time_20261021.formal_job',
            '--config',str(base/'SCIENTIFIC_JOB.json')],base,environment,base,Path(job['output']))
        final_path=base/'formal_run/attempts/attempt001/FINAL.json'
        final=read(final_path) if final_path.exists() else dict(status='SCIENTIFIC_EXIT_WITHOUT_FINAL',
            actual_optimizer_updates='UNKNOWN_NO_RECEIPT')
        if final_path.exists() and any(final.get(k)!=expected[k]
                for k in ('endpoint','notebook_uuid','contract_sha256')):
            raise ValueError('Scientific final belongs to another run')
        durable_new(base/'CLOUD_FINAL.json',dict(final,**expected,scientific_exit_code=code,
            execution_owner_thread=execution['execution_owner_thread'],child=child,
            worker_exit_sha256=file_sha(base/'WORKER_EXIT.json')))
        return 0 if code==0 and final.get('status') in ('FORMAL36_COMPLETE','PAUSED_AT_UNIT_BOUNDARY') else 2
    except BaseException as error:
        durable_new(base/'CLOUD_FAILURE.json',dict(expected,execution_owner_thread=execution['execution_owner_thread'],
            error_type=type(error).__name__,scientific_dispatch_attempted=dispatched,
            supervisor=identity(os.getpid()),stop_requested=(base/'STOP').exists(),automatic_replay=False))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True)
    raise SystemExit(run(parser.parse_args().base))
