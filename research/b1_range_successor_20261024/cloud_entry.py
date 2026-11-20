"""Cold interpreter to isolated training interpreter on one assigned B1 VM."""
from pathlib import Path
import argparse
import os
import sys
from .cold_start import prepare
from .runtime import ScopedStop
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic

TASK='B1-RANGE-RESTORE-SUCCESSOR-20261024'
OWNER='01a1697a-601b-7c50-bc59-0cda4d940adf'


def run(base,job_sha256):
    base=Path(base).resolve();job=base/'JOB_CONFIG.json'
    if sha(job)!=job_sha256:raise ValueError('Exact host-bound cold job required')
    config=read(job)
    if config['task_id']!=TASK or config['owner_thread']!=OWNER:
        raise ValueError('Assigned B1 task and sole owner required')
    if not config.get('endpoint') or not config.get('notebook_uuid'):
        raise ValueError('Actual assigned VM identity required')
    if (base/'STOP').exists():raise ScopedStop('STOP before cold entry')
    source=base/'source';index=base/'SOURCE_INDEX.json'
    if sha(index)!=config['source_index_sha256']:raise ValueError('Original host source index differs')
    relative='research/b1_formal30_20261024/cloud_entry.py'
    if Path(__file__).resolve()!=source/relative or sha(__file__)!=read(index)['sources'][relative]['sha256']:
        raise ValueError('Cold entry must execute from its exact bound source packet')
    os.environ['B1_EXCHANGE_BASE']=str(base)
    result=prepare(base,source,index,config['source_index_sha256'],config['execution_specification'])
    if (base/'STOP').exists():raise ScopedStop('STOP before training interpreter handoff')
    package=Path(result['deployment']).resolve();package.relative_to(base)
    # Keep the venv executable path: resolving its normal symlink would select
    # the system interpreter and discard the restored environment.
    python=Path(result['python']).absolute()
    if (python!=base/'venv/bin/python' or python.parent.resolve()!=base/'venv/bin'
            or not python.is_file() or not (base/'venv/pyvenv.cfg').is_file()):
        raise ValueError('Exact restored venv executable and configuration required')
    if result['status']!='COLD_INPUTS_VALIDATED_QUALIFICATION_REQUIRED' or result['release_eligible'] is not False:
        raise ValueError('Actual cold preparation evidence required')
    argv=[str(python),'-B','-m','research.b1_formal30_20261024.student_sequence',
          '--base',str(base),'--package',str(package)]
    atomic(base/'TRAINING_INTERPRETER_HANDOFF.json',dict(argv=argv,job_sha256=job_sha256,
        cold_prepared_sha256=sha(base/'COLD_PREPARED.json'),deployment_contract_id=result['deployment_contract_id'],
        status='EXEC_INTENT_NOT_TRAINING_COMPLETION',release_eligible=False))
    env=dict(os.environ,PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    os.chdir(package)
    # Linux exec retains the outer launcher's exact child while clearing all
    # bootstrap Python modules. Only the new interpreter imports deployment T1.
    os.execve(str(python),argv,env)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True);parser.add_argument('--job-sha256',required=True)
    args=parser.parse_args();run(args.base,args.job_sha256)
