"""Bind the unchanged formal36 worker to the verified restored contract."""
from pathlib import Path
import uuid
from research.act_time_20261021.formal_contract import read,file_sha
from research.act_time_20261021.formal_evaluate import preflight
from research.pusht_formal_eval_20261024.ledger import durable_new
from .cold_prepare import EXECUTOR,asset
from .expected_contract import prediction
from .cold_access import identity,active_slot
import time


def bind(root,plan,execution):
    root=Path(root).resolve()
    if execution.get('execution_owner_thread')!=EXECUTOR:
        raise ValueError('Current sole executor required')
    for key in ('notebook_uuid','boot_id'):
        if str(uuid.UUID(execution[key]))!=execution[key]:raise ValueError('Canonical deployment identity required')
    expected=prediction(root,read(asset(root,plan['contract'])))
    if expected!=plan['expected_restored_contract']:
        raise ValueError('Host expected restored contract differs')
    restored=root/'CONTRACT_RESTORED.json'
    if restored.stat().st_size!=expected['bytes'] or file_sha(restored)!=expected['sha256']:
        raise ValueError('Actual restored contract bytes differ')
    contract=preflight(restored,root)
    if contract['owner_thread']!=plan['scientific_owner_thread']:
        raise ValueError('Original scientific reservation owner differs')
    transport=asset(root,plan['transport']);namespace=asset(root,plan['namespace'])
    if read(namespace)['parent_id']!='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO':
        raise ValueError('Original ACT-TIME namespace required')
    validity=plan['access_exchange']['required_validity_seconds']
    if type(validity) is not int or not 120<=validity<=3300:raise ValueError('Explicit access reserve required')
    remote=execution['remote_base']
    if str(root)!=remote or not remote.startswith('/content/'):
        raise ValueError('Actual cloud package root required')
    if (root/'SCIENTIFIC_JOB.json').exists():raise FileExistsError('Scientific job already bound')
    access=active_slot(root,read(root/'COLD_ACCESS_HANDOFF.json'),
        identity(contract,expected['sha256'],execution,read(namespace)),
        execution['initial_access_sha256'],time.time()+validity)
    job=dict(task_id=contract['task'],owner_thread=contract['owner_thread'],package_root=str(root),
        output=str(root/'formal_run'),contract_path='CONTRACT_RESTORED.json',contract_sha256=expected['sha256'],
        transport_path=str(transport),transport_sha256=plan['transport']['sha256'],namespace_path=str(namespace),
        access_path=str(access),remote_base=remote,access_exchange=plan['access_exchange'],
        attempt_id='attempt001',endpoint=execution['endpoint'],notebook_uuid=execution['notebook_uuid'])
    durable_new(root/'SCIENTIFIC_JOB.json',job)
    durable_new(root/'EXECUTION_BINDING.json',dict(execution=execution,scientific_owner_thread=contract['owner_thread'],
        metadata_contract_sha256=plan['contract']['sha256'],restored_contract_sha256=expected['sha256'],
        job_sha256=file_sha(root/'SCIENTIFIC_JOB.json'),status='BOUND_NOT_DISPATCHED'))
    return job
