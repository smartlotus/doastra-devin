"""Supervise the staged eval worker inside the pinned cloud environment."""
from pathlib import Path
import argparse
import os
import sys
import time
from research.pusht_formal_eval_20261024.ledger import read,durable_new,Ledger
from research.pusht_formal_eval_20261024.process import dispatch,identity

CONTEXT_KEYS=('task_id','endpoint','notebook_uuid','source_packet_sha256')


def main(base):
    base=Path(base).resolve();job=read(base/'JOB_CONFIG.json');context={k:job[k] for k in CONTEXT_KEYS}
    config=read(base/'CONFIG_DEPLOYED.json');own=identity(os.getpid())
    from .deployment import validate as validate_deployment
    validate_deployment(base,config)
    from .run_worker import asset
    from .continuation import factory
    contract=read(asset(base,config['contract']));manifest=read(asset(base,config['continuation']))
    make_ledger=factory(base,contract,manifest)
    deployment=config['deployment_identity']
    if deployment!=dict(notebook_uuid=context['notebook_uuid'],boot_id=own['boot_id']):raise ValueError('Actual supervisor deployment differs')
    with (base/'CLOUD_OWNER.claim').open('x') as stream:stream.write(str(os.getpid()))
    output=base/'work'
    if (base/config['output']).resolve()!=output:raise ValueError('Eval worker output must be original work directory')
    before=set((output/'loads').glob('*/RESULT.json'))
    env=dict(os.environ,PYTHONPATH=str(base),CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',
        MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',
        DOASTRA_ACCESS_FILE=str(base/'private/access.json'),DOASTRA_PROVIDER_PRIVATE=str(base/'private/provider'),
        DOASTRA_EXCHANGE_BASE=str(base),DOASTRA_PROVIDER_ENDPOINT=context['endpoint'])
    from research.pusht_formal_eval_20261024.ledger import digest
    final=dict(context=context,launcher=own,status='FAILED_OR_UNKNOWN',counts=None,worker=None,
        continuation_sha256=digest(manifest),deployment_identity=deployment)
    try:
        def observe(owner):
            # Append observations; these are not authoritative terminal receipts.
            target=base/'observations'/('STATE_'+str(time.time_ns())+'.json')
            contract_path=output/'evaluation/CONTRACT.json'
            summary=make_ledger(output/'evaluation',read(contract_path)).summary() if contract_path.exists() else None
            durable_new(target,dict(worker=owner,summary=summary,epoch=time.time()))
        owner,code=dispatch([sys.executable,'-B','-m','research.act_eval_suffix_20261024.run_worker',
            '--root',str(base),'--config',str(base/'CONFIG_DEPLOYED.json')],base,env,base,output,observe=observe)
        final['worker']=owner
        if code!=0:raise RuntimeError('Original eval worker exited unsuccessfully')
        returned=set((output/'loads').glob('*/RESULT.json'))-before
        if len(returned)!=1:raise ValueError('One original worker return required')
        result=read(next(iter(returned)));status=result['status']
        contract=read(output/'evaluation/CONTRACT.json');summary=make_ledger(output/'evaluation',contract).summary()
        if summary['counts']['UNKNOWN_OPEN_NO_REPLAY']!=1:raise ValueError('New unresolved suffix episode')
        counts=summary['counts']
        if status=='SUFFIX383_COMPLETE_WITH_HISTORICAL_UNKNOWN' and counts['NOT_RUN']==0:final['status']=status
        elif status.startswith('PAUSED_'):final['status']='PAUSED_AT_EPISODE_BOUNDARY'
        else:raise ValueError('Worker terminal status differs')
        final.update(counts=counts,worker_result=next(iter(returned)).relative_to(base).as_posix())
    except BaseException as error:
        final['error_type']=type(error).__name__
        if (base/'WORKER_EXIT.json').exists():final['worker']=read(base/'WORKER_EXIT.json')['child']
    durable_new(base/'FINAL.json',final)
    return final


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True)
    main(parser.parse_args().base)
