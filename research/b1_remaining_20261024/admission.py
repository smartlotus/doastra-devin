"""Bind one new paired120 workload to existing lifecycle and public ledger."""
import json
import math
from pathlib import Path
import tarfile
import time
from .completed_prefix import scoped_order, ORDER, sha

ROOT = Path(__file__).resolve().parents[2]
TASK = 'B1-NEXT-PAIRED120-20261024'
OWNER = '01a1697a-601b-7c50-bc59-0cda4d940adf'
LEDGER = 'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json'


def read(path):
    return json.loads(Path(path).read_bytes())


def validate(path, ticket_path=None, root=ROOT, require_access=True):
    # Imports use the existing host transport already installed by host.py.
    from binding import POLICY
    from direct_live import validate_route
    root = Path(root).resolve()
    b = read(path)
    expected = dict(schema='b1.next-model.host.v1', scope=TASK, scientific_task_id=TASK,
        owner_thread=OWNER, sdk_request=dict(variant='GPU', accelerator='T4', shape=0),
        max_new_assignments=1, replacement_attempts=0, policy_mode=POLICY,
        ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2')
    if any(b.get(k) != v for k, v in expected.items()):
        raise ValueError('Exact next-model host scope required')
    if Path(b['canonical_project_root']).resolve() != root:
        raise ValueError('Wrong project root')
    validate_route(b)
    for name in ('run_dir', 'private_dir', 'access_path', 'sdk_credential_path'):
        Path(b[name]).resolve().relative_to(root)
    def bound(relative, digest):
        p = (root / relative).resolve()
        p.relative_to(root)
        if sha(p) != digest:
            raise ValueError('Frozen input/source differs: ' + relative)
        return p
    if 'allocation_scope' in b:
        allocation=read(bound(b['allocation_contract_path'],b['allocation_contract_sha256']))
        if (allocation.get('allocation_scope')!=b['allocation_scope']
                or b['allocation_scope']==TASK or not b['allocation_scope'].startswith(TASK+'-ALLOCATION-')
                or allocation.get('scientific_task_id')!=TASK
                or allocation.get('authorization')!='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'
                or allocation.get('max_new_assignments')!=1 or allocation.get('replacement_attempts')!=0
                or allocation.get('prior_attempt_reopened') is not False):
            raise ValueError('Independent finite successor allocation contract required')
        evidence=allocation['predecessor_reconciliation']
        prior=read(bound(evidence['path'],evidence['sha256']))
        if (prior.get('is_assignment') is not False or prior.get('model_calls')!=0
                or prior.get('training_not_dispatched') is not True
                or prior.get('notebook_uuid')!=allocation['predecessor_notebook_uuid']):
            raise ValueError('Prior allocation must have no dispatched computation')
        if 'additional_closed_attempt' in allocation:
            closed=allocation['additional_closed_attempt']
            release=read(bound(closed['path'],closed['sha256']))
            if release.get('status')!='RELEASE_CONFIRMED' or release.get('model_calls')!=0:
                raise ValueError('Additional bootstrap attempt must be released without compute')
        old_run=(root/allocation['predecessor_run']).resolve();old_run.relative_to(root)
        if Path(b['run_dir']).resolve()==old_run:
            raise ValueError('Consumed allocation run cannot be reopened')
        for name in ('BINDING.json','REMOTE_BINDING.json','COMPUTE_DISPATCH_INTENT.json'):
            if (old_run/name).exists():raise ValueError('Predecessor dispatch identity requires reconciliation')
    required = {f'research/b1_remaining_20261024/{name}.py'
                for name in ('admission', 'host', 'host_entry', 'launch_retained', 'readback', 'completed_prefix')}
    if not required <= set(b['source_sha256']):
        raise ValueError('Actual host entry and validation sources must be frozen')
    for name, digest in b['source_sha256'].items():
        bound(name, digest)
    if b.get('source_delivery') not in (None,'PUBLISHED_DRIVE_RANGE_GET'):
        raise ValueError('Unsupported source delivery')
    if b.get('source_delivery')=='PUBLISHED_DRIVE_RANGE_GET':
        source='research/b1_remaining_20261024/source_download.py'
        if source not in b['source_sha256']:raise ValueError('Published source downloader must be frozen')
    inputs = read(bound(b['inputs_path'], b['inputs_sha256']))
    scope = read(bound(inputs['scope_path'], inputs['scope_sha256']))
    if b.get('original_contract_sha256') != inputs['scope_sha256'] or b.get('input_sha256') != inputs['index_sha256']:
        raise ValueError('Lifecycle contract and input bindings differ')
    spec = inputs['job_config']['execution_specification']
    expected_spec = dict(allowed_model_ids=['dose120_seed886101'], formal_updates=10000,
        qualification_optimizer_calls=3, max_allocations=1, replacement_allocations=0,
        development_roots=[], offline_root=None, offline_frames=[])
    if (scope.get('task_id') != TASK or scope.get('original_run_reopened') is not False
            or scope.get('execution_specification') != spec
            or any(spec.get(k) != v for k, v in expected_spec.items())):
        raise ValueError('Exact registered next-model scope required; evaluation is separate')
    observations = spec.get('resource_observations', {})
    keys = {'cu_available_observed', 'cu_per_hour_observed', 'seconds_per_update_observed', 'prep_io_qualification_hours'}
    if (set(observations) != keys or not spec.get('resource_evidence')
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in observations.values())
            or observations['seconds_per_update_observed'] <= 0):
        raise ValueError('Actual finite resource observations and provenance required before allocation')
    for name in ('bootstrap', 'unpack'):
        bound(inputs[name+'_path'], inputs[name+'_sha256'])
    packet = bound(inputs['packet_path'], inputs['packet_sha256'])
    index = read(bound(inputs['index_path'], inputs['index_sha256']))
    if inputs['job_config']['source_index_sha256'] != inputs['index_sha256']:
        raise ValueError('Cold job/index mismatch')
    package = (root / inputs['package_path']).resolve()
    package.relative_to(root)
    for relative, row in index['sources'].items():
        p = (package / relative).resolve()
        p.relative_to(package)
        if p.stat().st_size != row['size_bytes'] or sha(p) != row['sha256']:
            raise ValueError('Staged source member differs')
    with tarfile.open(packet) as tf:
        members = tf.getmembers()
        if len(members) != len(index['sources']) or {m.name for m in members} != set(index['sources']):
            raise ValueError('Packet/index membership differs')
        import hashlib
        for member in members:
            row = index['sources'][member.name]
            if (not member.isfile() or member.size != row['size_bytes']
                    or hashlib.sha256(tf.extractfile(member).read()).hexdigest() != row['sha256']):
                raise ValueError('Packet/index bytes differ')
    scoped_order(package, {'execution_scope': dict(status='EXACT_MODEL_SCOPE_FROZEN',
        allowed_model_ids=spec['allowed_model_ids'], external_completed_prefix=spec['external_completed_prefix'])},
        dict(contract_id='8074604ef944a0a8df586a41b199818d272830782254b213aeab84f61162d795',
             experiment=dict(model_order=ORDER)))
    if Path(b['run_dir']).resolve() == (root/'reports/b1_confirmed_bootstrap_20261024/run001').resolve():
        raise ValueError('Completed predecessor cannot be reopened')
    if b.get('completed_predecessor_sha256') != spec['external_completed_prefix']['acceptance']['sha256']:
        raise ValueError('Explicit completed predecessor identity required')
    publication = read(bound(inputs['source_publication_path'], inputs['source_publication_sha256']))
    ref = publication['provider_receipt']
    if (publication.get('status') != 'SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED'
            or ref.get('sha256') != inputs['packet_sha256'] or ref.get('bytes') != packet.stat().st_size
            or ref.get('line') != 'b1' or ref.get('parent_id') != '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
            or ref.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not ref.get('file_id')):
        raise ValueError('Actual source publication full-byte proof required')
    if require_access:
        access = read(b['access_path'])
        if set(access) != {'access_token', 'expires_at_epoch', 'scopes'} or access['expires_at_epoch'] <= time.time()+1290:
            raise ValueError('Actual credential operation reserve required')
    if ticket_path:
        ticket = read(ticket_path)
        expected = dict(status='B1_NEXT_MODEL_GPU_ADMITTED', scope=TASK, owner_thread=OWNER,
            host_binding_sha256=sha(path), inputs_sha256=b['inputs_sha256'], hardware='GPU', accelerator='T4',
            max_new_assignments=1, replacement_attempts=0, resource_policy_mode=POLICY)
        if any(ticket.get(k) != v for k, v in expected.items()):
            raise ValueError('Exact next-model public ticket required')
        if 'allocation_scope' in b and any(ticket.get(k)!=b[k] for k in
                ('allocation_scope','allocation_contract_sha256')):
            raise ValueError('Ticket must bind independent allocation scope and budget')
        ledger = read(root/LEDGER)
        rows = [v for v in ledger['reservations'] if v.get('ticket_sha256') == sha(ticket_path)]
        if ledger.get('coordinator_thread') != OWNER or len(rows) != 1 or rows[0].get('host_binding_sha256') != sha(path):
            raise ValueError('Existing sole public ledger reservation required')
    return b, inputs, scope
